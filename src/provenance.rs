//! Provenance required for reproducible Landfold result artifacts.

use std::collections::HashSet;

use serde_json::{Value, json};

use crate::artifact::{EMBEDDING_SCHEMA, FES_SCHEMA, PROJECTION_SCHEMA};
use crate::trajectory::FrameBatch;

/// Version of the provenance object embedded in Landfold result artifacts.
pub const PROVENANCE_SCHEMA: &str = "landfold.provenance.v1";
pub const EON_COMPATIBILITY_SCHEMA: &str = "eon.compatibility.v1";
/// Objective layouts of eindir whose records this build reads. rgpot 3.8 and
/// 4.0 with eindir 0.6 write layout 1, and rgpot 4.1 with eindir 0.8 writes
/// layout 3. A record names the layout but holds no objective, so the layout
/// can differ from the one that this build links.
pub const EINDIR_OBJECTIVE_LAYOUTS: [u32; 2] = [1, 3];

/// Compatibility and input identity for a Landfold analysis.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Provenance {
    /// Versioned provenance schema.
    pub schema: &'static str,
    /// Stable identifier for the anneal run or source trajectory.
    pub run_id: String,
    /// SHA-256 digest of the exact source artifact, prefixed with `sha256:`.
    pub input_digest: String,
    /// Producer identifier, normally `rgpot` or a named trajectory source.
    pub engine_id: String,
    /// Exact `eindir` source revision for objective-engine producers.
    pub eindir_revision: Option<String>,
    /// Producer protocol family.
    pub protocol_family: String,
    /// Wire-incompatible producer protocol revision.
    pub protocol_major: u16,
    /// Additive producer protocol revision.
    pub protocol_minor: u16,
    /// Layout revision of the producer's ABI. This is the ABI of eindir's
    /// objective for `rgpot.potentials` and `eindir.objective`, and the ABI of
    /// the optimizer library for `eon.objective`.
    pub abi_layout_revision: u32,
    /// Major revision of the same ABI.
    pub abi_major: u16,
    /// Minor revision of the same ABI.
    pub abi_minor: u16,
    /// DLPack major revision used by the source bridge.
    pub dlpack_major: u16,
    /// DLPack minor revision used by the source bridge.
    pub dlpack_minor: u16,
    /// Complete stamp of the eOn engine behind the input.
    pub engine: Option<EngineCompatibility>,
    /// Length unit that the source frames declare.
    pub length_unit: Option<String>,
    /// IDs of the source frames in the order of the file.
    pub frame_ids: Vec<u64>,
}

/// Compatibility stamp carried by eOn's `EngineCompatibility` Cap'n Proto
/// record and its JSON representation.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EngineCompatibility {
    pub schema: String,
    pub engine_id: String,
    pub protocol_family: String,
    pub protocol_major: u16,
    pub protocol_minor: u16,
    pub abi_major: u16,
    pub abi_minor: u16,
    pub layout_revision: u32,
    pub build_identity: String,
    pub readcon_spec_version: Option<u16>,
    pub readcon_min_version: Option<String>,
    pub eon_schema_min_version: Option<String>,
    pub rgpycrumbs_min_version: Option<String>,
    pub chemparseplot_min_version: Option<String>,
    pub rgpot_name: Option<String>,
    pub rgpot_version: Option<String>,
}

impl EngineCompatibility {
    /// Read the stamp from the text of eOn's `results.dat`. A line has a value
    /// and a key, and the last line with a key counts, as in eOn's own reader.
    pub fn from_results_dat(text: &str) -> Result<Self, String> {
        let mut stamp = serde_json::Map::new();
        for line in text.lines() {
            let mut words = line.split_whitespace();
            let (Some(value), Some(key)) = (words.next(), words.next()) else {
                continue;
            };
            let (field, is_number) = match key {
                "compatibility_schema" => ("schema", false),
                "engine_id" => ("engineId", false),
                "engine_build_identity" => ("buildIdentity", false),
                "compatibility_engine_protocol_family" => ("protocolFamily", false),
                "compatibility_engine_protocol_major" => ("protocolMajor", true),
                "compatibility_engine_protocol_minor" => ("protocolMinor", true),
                "compatibility_engine_abi_major" => ("abiMajor", true),
                "compatibility_engine_abi_minor" => ("abiMinor", true),
                "compatibility_engine_layout_revision" => ("layoutRevision", true),
                "compatibility_readcon_spec_version" => ("readconSpecVersion", true),
                "compatibility_readcon_min_version" => ("readconMinVersion", false),
                "compatibility_eon_schema_min_version" => ("eonSchemaMinVersion", false),
                "compatibility_rgpycrumbs_min_version" => ("rgpycrumbsMinVersion", false),
                "compatibility_chemparseplot_min_version" => ("chemparseplotMinVersion", false),
                "rgpot_name" => ("rgpotName", false),
                "rgpot_version" => ("rgpotVersion", false),
                _ => continue,
            };
            let value = if is_number {
                let number: u64 = value.parse().map_err(|_| {
                    format!("results.dat: {key} must be a whole number, got {value}")
                })?;
                json!(number)
            } else {
                json!(value)
            };
            stamp.insert(field.into(), value);
        }
        if !stamp.contains_key("protocolFamily") {
            return Err(
                "results.dat has no compatibility_engine_protocol_family. eOn 3.6 and later \
                 write it when rgmin runs the optimizer"
                    .into(),
            );
        }
        Self::from_json(&Value::Object(stamp)).map_err(|error| format!("results.dat: {error}"))
    }

    pub fn from_json(value: &Value) -> Result<Self, String> {
        let object = value
            .as_object()
            .ok_or_else(|| "eOn engine compatibility must be an object".to_owned())?;
        let text = |key: &str| -> Result<String, String> {
            object
                .get(key)
                .and_then(Value::as_str)
                .filter(|value| !value.trim().is_empty())
                .map(str::to_owned)
                .ok_or_else(|| format!("eOn engine compatibility requires string field {key}"))
        };
        let integer = |key: &str| -> Result<u64, String> {
            object
                .get(key)
                .and_then(Value::as_u64)
                .ok_or_else(|| format!("eOn engine compatibility requires integer field {key}"))
        };
        let optional_integer = |key: &str| -> Result<Option<u16>, String> {
            object
                .get(key)
                .map(|value| {
                    value
                        .as_u64()
                        .ok_or_else(|| {
                            format!("eOn engine compatibility field {key} must be an integer")
                        })
                        .and_then(|value| {
                            u16::try_from(value).map_err(|_| {
                                format!("eOn engine compatibility field {key} exceeds UInt16")
                            })
                        })
                })
                .transpose()
        };
        let optional_text = |key: &str| -> Result<Option<String>, String> {
            object
                .get(key)
                .map(|value| {
                    value
                        .as_str()
                        .filter(|value| !value.trim().is_empty())
                        .map(str::to_owned)
                        .ok_or_else(|| {
                            format!(
                                "eOn engine compatibility field {key} must be a non-empty string"
                            )
                        })
                })
                .transpose()
        };
        let schema = text("schema")?;
        if schema != EON_COMPATIBILITY_SCHEMA {
            return Err(format!("unsupported eOn compatibility schema {schema}"));
        }
        let protocol_major = integer("protocolMajor")?;
        let protocol_minor = integer("protocolMinor")?;
        let abi_major = integer("abiMajor")?;
        let abi_minor = integer("abiMinor")?;
        let layout_revision = integer("layoutRevision")?;
        Ok(Self {
            schema,
            engine_id: text("engineId")?,
            protocol_family: text("protocolFamily")?,
            protocol_major: u16::try_from(protocol_major)
                .map_err(|_| "protocolMajor exceeds UInt16".to_owned())?,
            protocol_minor: u16::try_from(protocol_minor)
                .map_err(|_| "protocolMinor exceeds UInt16".to_owned())?,
            abi_major: u16::try_from(abi_major)
                .map_err(|_| "abiMajor exceeds UInt16".to_owned())?,
            abi_minor: u16::try_from(abi_minor)
                .map_err(|_| "abiMinor exceeds UInt16".to_owned())?,
            layout_revision: u32::try_from(layout_revision)
                .map_err(|_| "layoutRevision exceeds UInt32".to_owned())?,
            build_identity: text("buildIdentity")?,
            // An unset number of a packed `JobResult` reads as 0.
            readcon_spec_version: optional_integer("readconSpecVersion")?
                .filter(|&version| version != 0),
            readcon_min_version: optional_text("readconMinVersion")?,
            eon_schema_min_version: optional_text("eonSchemaMinVersion")?,
            rgpycrumbs_min_version: optional_text("rgpycrumbsMinVersion")?,
            chemparseplot_min_version: optional_text("chemparseplotMinVersion")?,
            rgpot_name: optional_text("rgpotName")?,
            rgpot_version: optional_text("rgpotVersion")?,
        })
    }

    pub fn to_json(&self) -> Value {
        let mut value = json!({
            "schema": self.schema,
            "engineId": self.engine_id,
            "protocolFamily": self.protocol_family,
            "protocolMajor": self.protocol_major,
            "protocolMinor": self.protocol_minor,
            "abiMajor": self.abi_major,
            "abiMinor": self.abi_minor,
            "layoutRevision": self.layout_revision,
            "buildIdentity": self.build_identity,
        });
        if let Some(version) = self.readcon_spec_version {
            value["readconSpecVersion"] = json!(version);
        }
        for (field, text) in [
            ("readconMinVersion", &self.readcon_min_version),
            ("eonSchemaMinVersion", &self.eon_schema_min_version),
            ("rgpycrumbsMinVersion", &self.rgpycrumbs_min_version),
            ("chemparseplotMinVersion", &self.chemparseplot_min_version),
            ("rgpotName", &self.rgpot_name),
            ("rgpotVersion", &self.rgpot_version),
        ] {
            if let Some(text) = text {
                value[field] = json!(text);
            }
        }
        value
    }
}

/// Accept the schema of a Landfold product.
fn known_artifact(schema: &str) -> Result<&str, String> {
    if [EMBEDDING_SCHEMA, FES_SCHEMA, PROJECTION_SCHEMA].contains(&schema) {
        Ok(schema)
    } else {
        Err(format!("unsupported Landfold artifact schema {schema:?}"))
    }
}

impl Provenance {
    /// Convert an eOn engine stamp into Landfold's artifact provenance. The
    /// stamp names no DLPack revision, and the record then has 1.0.
    pub fn from_eon_compatibility(
        run_id: impl Into<String>,
        input_digest: impl Into<String>,
        compatibility: &EngineCompatibility,
    ) -> Result<Self, String> {
        let mut provenance = Self::from_fields(
            run_id,
            input_digest,
            &compatibility.engine_id,
            None,
            &compatibility.protocol_family,
            compatibility.protocol_major,
            compatibility.protocol_minor,
            compatibility.layout_revision,
            compatibility.abi_major,
            compatibility.abi_minor,
            1,
            0,
        )?;
        provenance.engine = Some(compatibility.clone());
        Ok(provenance)
    }

    /// Add the length unit and the frame IDs of the source.
    pub fn with_frames(mut self, batch: &FrameBatch) -> Result<Self, String> {
        self.length_unit = batch.length_unit.clone();
        self.frame_ids = batch.frame_ids.clone();
        self.validate()?;
        Ok(self)
    }

    /// Read an entry of `landfoldArtifacts` in eOn's `JobResult`. Returns the
    /// schema of the product and its record.
    pub fn from_eon_artifact(value: &Value) -> Result<(String, Self), String> {
        let text = |key: &str| {
            value
                .get(key)
                .and_then(Value::as_str)
                .ok_or_else(|| format!("eOn artifact requires string field {key}"))
        };
        let schema = known_artifact(text("schema")?)?;
        let engine = value
            .get("engineCompatibility")
            .ok_or("eOn artifact requires field engineCompatibility")?;
        let provenance = Self::from_eon_compatibility(
            text("sourceRunId")?,
            text("inputDigest")?,
            &EngineCompatibility::from_json(engine)?,
        )?;
        Ok((schema.to_owned(), provenance))
    }

    /// Entry of `landfoldArtifacts` in eOn's `JobResult` for a product with
    /// this schema. eOn keeps the geometry on the `JobResult`, so the entry has
    /// no length unit and no frame IDs.
    pub fn to_eon_artifact(&self, schema: &str) -> Result<Value, String> {
        let engine = self
            .engine
            .as_ref()
            .ok_or("an eOn artifact requires the stamp of an eOn engine")?;
        Ok(json!({
            "schema": known_artifact(schema)?,
            "sourceRunId": self.run_id,
            "inputDigest": self.input_digest,
            "engineCompatibility": engine.to_json(),
        }))
    }

    /// Check that this build can use artifacts of the producer. eOn, rgpot and
    /// eindir need protocol 1. The objectives of rgpot and eindir also need the
    /// eindir ABI that this build links, with a layout in
    /// [`EINDIR_OBJECTIVE_LAYOUTS`]. Minor revisions only add to an interface,
    /// and other producers are recorded without a check.
    pub fn check_compatible(&self) -> Result<(), String> {
        let linked = eindir_core::ffi::eindir_core_abi_stamp();
        let refuse = |name: &str, found: u32, needed: &str| {
            Err(format!(
                "incompatible {} artifact: {name} {found}, this build needs {needed}",
                self.protocol_family
            ))
        };
        let mut revisions = vec![("protocol", self.protocol_major.into(), 1)];
        match self.protocol_family.as_str() {
            "eon.objective" => {}
            "rgpot.potentials" | "eindir.objective" => {
                if !EINDIR_OBJECTIVE_LAYOUTS.contains(&self.abi_layout_revision) {
                    let layouts = EINDIR_OBJECTIVE_LAYOUTS.map(|layout| layout.to_string());
                    return refuse(
                        "eindir objective layout",
                        self.abi_layout_revision,
                        &layouts.join(" or "),
                    );
                }
                revisions.extend([
                    ("eindir ABI", self.abi_major.into(), linked.abi_major),
                    ("DLPack", self.dlpack_major.into(), linked.dlpack_major),
                ]);
            }
            _ => return Ok(()),
        }
        for (name, found, needed) in revisions {
            if found != needed {
                return refuse(name, found, &needed.to_string());
            }
        }
        Ok(())
    }

    /// Construct and validate a source provenance record.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        run_id: impl Into<String>,
        input_digest: impl Into<String>,
        engine_id: impl Into<String>,
        protocol_family: impl Into<String>,
        protocol_major: u16,
        protocol_minor: u16,
        abi_layout_revision: u32,
        dlpack_major: u16,
        dlpack_minor: u16,
    ) -> Result<Self, String> {
        Self::from_fields(
            run_id,
            input_digest,
            engine_id,
            None,
            protocol_family,
            protocol_major,
            protocol_minor,
            abi_layout_revision,
            1,
            0,
            dlpack_major,
            dlpack_minor,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn from_fields(
        run_id: impl Into<String>,
        input_digest: impl Into<String>,
        engine_id: impl Into<String>,
        eindir_revision: Option<String>,
        protocol_family: impl Into<String>,
        protocol_major: u16,
        protocol_minor: u16,
        abi_layout_revision: u32,
        abi_major: u16,
        abi_minor: u16,
        dlpack_major: u16,
        dlpack_minor: u16,
    ) -> Result<Self, String> {
        let provenance = Self {
            schema: PROVENANCE_SCHEMA,
            run_id: run_id.into(),
            input_digest: input_digest.into(),
            engine_id: engine_id.into(),
            eindir_revision,
            protocol_family: protocol_family.into(),
            protocol_major,
            protocol_minor,
            abi_layout_revision,
            abi_major,
            abi_minor,
            dlpack_major,
            dlpack_minor,
            engine: None,
            length_unit: None,
            frame_ids: Vec::new(),
        };
        provenance.validate()?;
        Ok(provenance)
    }

    /// Construct a validated record with the exact objective-engine source revision.
    #[allow(clippy::too_many_arguments)]
    pub fn new_with_eindir_revision(
        run_id: impl Into<String>,
        input_digest: impl Into<String>,
        engine_id: impl Into<String>,
        protocol_family: impl Into<String>,
        protocol_major: u16,
        protocol_minor: u16,
        abi_layout_revision: u32,
        dlpack_major: u16,
        dlpack_minor: u16,
        eindir_revision: impl Into<String>,
    ) -> Result<Self, String> {
        Self::from_fields(
            run_id,
            input_digest,
            engine_id,
            Some(eindir_revision.into()),
            protocol_family,
            protocol_major,
            protocol_minor,
            abi_layout_revision,
            1,
            0,
            dlpack_major,
            dlpack_minor,
        )
    }

    /// Validate fields that make the artifact joinable to a source run.
    pub fn validate(&self) -> Result<(), String> {
        if self.run_id.trim().is_empty() {
            return Err("run ID must not be empty".into());
        }
        let digest = self
            .input_digest
            .strip_prefix("sha256:")
            .ok_or_else(|| "input digest must use the sha256: prefix".to_owned())?;
        if digest.len() != 64 || !digest.bytes().all(|byte| byte.is_ascii_hexdigit()) {
            return Err("input digest must contain 64 hexadecimal SHA-256 digits".into());
        }
        if self.engine_id.trim().is_empty() || self.protocol_family.trim().is_empty() {
            return Err("engine ID and protocol family must not be empty".into());
        }
        if let Some(revision) = self.eindir_revision.as_deref() {
            if revision.len() != 40 || !revision.bytes().all(|byte| byte.is_ascii_hexdigit()) {
                return Err("eindir revision must be a 40-digit hexadecimal commit".into());
            }
        } else if self.engine_id == "rgpot" {
            return Err("rgpot provenance must include the eindir revision".into());
        }
        if self.protocol_major == 0
            || self.abi_major == 0
            || self.abi_layout_revision == 0
            || self.dlpack_major == 0
        {
            return Err("protocol, ABI, and DLPack major revisions must be nonzero".into());
        }
        if let Some(engine) = &self.engine
            && (
                &engine.engine_id,
                &engine.protocol_family,
                (engine.protocol_major, engine.protocol_minor),
                (engine.abi_major, engine.abi_minor),
                engine.layout_revision,
            ) != (
                &self.engine_id,
                &self.protocol_family,
                (self.protocol_major, self.protocol_minor),
                (self.abi_major, self.abi_minor),
                self.abi_layout_revision,
            )
        {
            return Err("the engine stamp disagrees with the record around it".into());
        }
        if self
            .length_unit
            .as_deref()
            .is_some_and(|unit| unit.trim().is_empty())
        {
            return Err("length unit must not be empty".into());
        }
        if self.frame_ids.iter().collect::<HashSet<_>>().len() != self.frame_ids.len() {
            return Err("frame IDs must be unique".into());
        }
        Ok(())
    }

    /// Serialize this provenance record as a compact `landfold.provenance.v1` JSON object.
    pub fn to_json(&self) -> Value {
        let mut obj = serde_json::Map::new();
        obj.insert("schema".into(), json!(self.schema));
        obj.insert("run_id".into(), json!(self.run_id));
        obj.insert("input_digest".into(), json!(self.input_digest));
        obj.insert("engine_id".into(), json!(self.engine_id));
        if let Some(ref rev) = self.eindir_revision {
            obj.insert("eindir_revision".into(), json!(rev));
        }
        obj.insert("protocol_family".into(), json!(self.protocol_family));
        obj.insert("protocol_major".into(), json!(self.protocol_major));
        obj.insert("protocol_minor".into(), json!(self.protocol_minor));
        obj.insert(
            "abi_layout_revision".into(),
            json!(self.abi_layout_revision),
        );
        obj.insert("abi_major".into(), json!(self.abi_major));
        obj.insert("abi_minor".into(), json!(self.abi_minor));
        obj.insert("dlpack_major".into(), json!(self.dlpack_major));
        obj.insert("dlpack_minor".into(), json!(self.dlpack_minor));
        if let Some(engine) = &self.engine {
            obj.insert("engine_compatibility".into(), engine.to_json());
        }
        if let Some(unit) = &self.length_unit {
            obj.insert("length_unit".into(), json!(unit));
        }
        if !self.frame_ids.is_empty() {
            obj.insert("frame_ids".into(), json!(self.frame_ids));
        }
        Value::Object(obj)
    }

    /// Parse and validate a `landfold.provenance.v1` JSON object. A record
    /// without an ABI revision has 1.0, as in [`Provenance::new`].
    pub fn from_json(value: &Value) -> Result<Self, String> {
        let object = value
            .as_object()
            .ok_or_else(|| "provenance must be a JSON object".to_owned())?;
        let text = |key: &str| -> Result<String, String> {
            object
                .get(key)
                .and_then(Value::as_str)
                .map(str::to_owned)
                .ok_or_else(|| format!("provenance.{key} must be a string"))
        };
        let optional_text = |key: &str| -> Result<Option<String>, String> {
            match object.get(key) {
                None | Some(Value::Null) => Ok(None),
                Some(Value::String(s)) => Ok(Some(s.clone())),
                Some(_) => Err(format!("provenance.{key} must be a string or null")),
            }
        };
        let u16_field = |key: &str| -> Result<u16, String> {
            let n = object
                .get(key)
                .and_then(Value::as_u64)
                .ok_or_else(|| format!("provenance.{key} must be a non-negative integer"))?;
            u16::try_from(n).map_err(|_| format!("provenance.{key} exceeds u16"))
        };
        let u32_field = |key: &str| -> Result<u32, String> {
            let n = object
                .get(key)
                .and_then(Value::as_u64)
                .ok_or_else(|| format!("provenance.{key} must be a non-negative integer"))?;
            u32::try_from(n).map_err(|_| format!("provenance.{key} exceeds u32"))
        };
        let schema = text("schema")?;
        if schema != PROVENANCE_SCHEMA {
            return Err(format!(
                "expected provenance schema {PROVENANCE_SCHEMA}, got {schema:?}"
            ));
        }
        let abi = |key: &str, default| match object.get(key) {
            None => Ok(default),
            Some(_) => u16_field(key),
        };
        let mut provenance = Self::from_fields(
            text("run_id")?,
            text("input_digest")?,
            text("engine_id")?,
            optional_text("eindir_revision")?,
            text("protocol_family")?,
            u16_field("protocol_major")?,
            u16_field("protocol_minor")?,
            u32_field("abi_layout_revision")?,
            abi("abi_major", 1)?,
            abi("abi_minor", 0)?,
            u16_field("dlpack_major")?,
            u16_field("dlpack_minor")?,
        )?;
        provenance.engine = object
            .get("engine_compatibility")
            .map(EngineCompatibility::from_json)
            .transpose()?;
        provenance.length_unit = optional_text("length_unit")?;
        if let Some(ids) = object.get("frame_ids") {
            provenance.frame_ids = ids
                .as_array()
                .and_then(|ids| ids.iter().map(Value::as_u64).collect())
                .ok_or("provenance.frame_ids must be an array of non-negative integers")?;
        }
        provenance.validate()?;
        Ok(provenance)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn eon_stamp() -> Value {
        serde_json::json!({
            "schema": "eon.compatibility.v1",
            "engineId": "eon",
            "protocolFamily": "eon.objective",
            "protocolMajor": 1,
            "protocolMinor": 0,
            "abiMajor": 1,
            "abiMinor": 1,
            "layoutRevision": 3,
            "buildIdentity": "eon-2.11.1+abc123"
        })
    }

    fn eon_record() -> Provenance {
        let stamp = EngineCompatibility::from_json(&eon_stamp()).unwrap();
        Provenance::from_eon_compatibility("run-42", format!("sha256:{}", "a".repeat(64)), &stamp)
            .unwrap()
    }

    #[test]
    fn reads_the_engine_stamp_of_a_results_file() {
        let text = "\
            2 termination_reason
            lbfgs opt_method
            eon.compatibility.v1 compatibility_schema
            unknown engine_id
            eon engine_id
            0123456 engine_build_identity
            eon.objective compatibility_engine_protocol_family
            1 compatibility_engine_protocol_major
            2 compatibility_engine_protocol_minor
            3 compatibility_engine_abi_major
            4 compatibility_engine_abi_minor
            5 compatibility_engine_layout_revision
            6 compatibility_readcon_spec_version
            0.14.9 compatibility_readcon_min_version
            0.2.3 compatibility_eon_schema_min_version
            1.10.4 compatibility_rgpycrumbs_min_version
            1.9.17 compatibility_chemparseplot_min_version
            morse_pt rgpot_name
            3.2.0 rgpot_version
            alone
            ";
        let stamp = EngineCompatibility::from_results_dat(text).unwrap();
        assert_eq!(
            stamp.to_json(),
            json!({
                "schema": "eon.compatibility.v1",
                "engineId": "eon",
                "buildIdentity": "0123456",
                "protocolFamily": "eon.objective",
                "protocolMajor": 1,
                "protocolMinor": 2,
                "abiMajor": 3,
                "abiMinor": 4,
                "layoutRevision": 5,
                "readconSpecVersion": 6,
                "readconMinVersion": "0.14.9",
                "eonSchemaMinVersion": "0.2.3",
                "rgpycrumbsMinVersion": "1.10.4",
                "chemparseplotMinVersion": "1.9.17",
                "rgpotName": "morse_pt",
                "rgpotVersion": "3.2.0",
            })
        );

        let error = |text: &str| EngineCompatibility::from_results_dat(text).unwrap_err();
        assert!(error("eon engine_id\n").contains("when rgmin runs the optimizer"));
        assert_eq!(
            error(&text.replace("5 compatibility_engine", "five compatibility_engine")),
            "results.dat: compatibility_engine_layout_revision must be a whole number, got five"
        );
        assert_eq!(
            error(&text.replace("0123456 engine_build_identity", "")),
            "results.dat: eOn engine compatibility requires string field buildIdentity"
        );
    }

    #[test]
    fn an_eon_artifact_keeps_the_product_the_source_and_the_engine() {
        let record = eon_record();
        for schema in [EMBEDDING_SCHEMA, FES_SCHEMA, PROJECTION_SCHEMA] {
            let entry = record.to_eon_artifact(schema).unwrap();
            assert_eq!(
                entry,
                json!({
                    "schema": schema,
                    "sourceRunId": "run-42",
                    "inputDigest": record.input_digest,
                    "engineCompatibility": eon_stamp(),
                })
            );
            assert_eq!(
                Provenance::from_eon_artifact(&entry),
                Ok((schema.to_owned(), record.clone()))
            );
            for key in [
                "schema",
                "sourceRunId",
                "inputDigest",
                "engineCompatibility",
            ] {
                let mut partial = entry.clone();
                partial.as_object_mut().unwrap().remove(key);
                let error = Provenance::from_eon_artifact(&partial).unwrap_err();
                assert!(error.ends_with(&format!("field {key}")), "{error}");
            }
        }

        let unknown = "landfold.analysis.v1";
        let error = record.to_eon_artifact(unknown).unwrap_err();
        assert!(error.contains(unknown), "{error}");
        let mut entry = record.to_eon_artifact(FES_SCHEMA).unwrap();
        entry["schema"] = json!(unknown);
        let error = Provenance::from_eon_artifact(&entry).unwrap_err();
        assert!(error.contains(unknown), "{error}");

        let mut without_stamp = record;
        without_stamp.engine = None;
        let error = without_stamp.to_eon_artifact(FES_SCHEMA).unwrap_err();
        assert!(error.contains("stamp of an eOn engine"), "{error}");
    }

    #[test]
    fn refuses_producers_that_this_build_cannot_use() {
        type Change = fn(&mut Provenance);
        let linked = eindir_core::ffi::eindir_core_abi_stamp();
        let revision = |number: u32| u16::try_from(number).unwrap();
        let record = |family: &str| {
            let mut record = eon_record();
            record.engine = None;
            record.protocol_family = family.into();
            record.abi_major = revision(linked.abi_major);
            record.abi_minor = revision(linked.abi_minor + 1);
            record.abi_layout_revision = linked.objective_layout;
            record.dlpack_major = revision(linked.dlpack_major);
            record.dlpack_minor = revision(linked.dlpack_minor + 1);
            record.protocol_minor = 7;
            record
        };
        let protocol: (&str, Change) = ("protocol", |record| record.protocol_major += 1);
        let interface: [(&str, Change); 3] = [
            ("eindir ABI", |record| record.abi_major += 1),
            ("eindir objective layout", |record| {
                record.abi_layout_revision += 1;
            }),
            ("DLPack", |record| record.dlpack_major += 1),
        ];
        for family in ["eon.objective", "rgpot.potentials", "eindir.objective"] {
            assert_eq!(record(family).check_compatible(), Ok(()), "{family}");
            let mut other = record(family);
            protocol.1(&mut other);
            assert_eq!(
                other.check_compatible(),
                Err(format!(
                    "incompatible {family} artifact: protocol 2, this build needs 1"
                ))
            );
            for (name, change) in interface {
                let mut other = record(family);
                change(&mut other);
                let checked = other.check_compatible();
                if family == "eon.objective" {
                    assert_eq!(checked, Ok(()), "{name}");
                } else {
                    let error = checked.unwrap_err();
                    let start = format!("incompatible {family} artifact: {name} ");
                    assert!(error.starts_with(&start), "{error}");
                }
            }
        }

        let mut trajectory = record("chemparseplot.trajectory");
        protocol.1(&mut trajectory);
        for (_, change) in interface {
            change(&mut trajectory);
        }
        assert_eq!(trajectory.check_compatible(), Ok(()));
    }

    #[test]
    fn reads_the_objective_layouts_of_rgpot_4_0_and_4_1() {
        let linked = eindir_core::ffi::eindir_core_abi_stamp().objective_layout;
        assert!(EINDIR_OBJECTIVE_LAYOUTS.contains(&linked));
        for family in ["rgpot.potentials", "eindir.objective"] {
            let checked = |layout| {
                let mut record = eon_record();
                record.engine = None;
                record.protocol_family = family.into();
                record.abi_layout_revision = layout;
                record.check_compatible()
            };
            assert_eq!([1, 3].map(checked), [Ok(()), Ok(())], "{family}");
            for layout in [2, 4] {
                assert_eq!(
                    checked(layout),
                    Err(format!(
                        "incompatible {family} artifact: eindir objective layout {layout}, \
                         this build needs 1 or 3"
                    ))
                );
            }
        }
    }

    #[test]
    fn the_record_and_its_engine_stamp_agree() {
        type Change = fn(&mut Provenance);
        let changes: [Change; 7] = [
            |record| record.engine_id.push('x'),
            |record| record.protocol_family.push('x'),
            |record| record.protocol_major += 1,
            |record| record.protocol_minor += 1,
            |record| record.abi_major += 1,
            |record| record.abi_minor += 1,
            |record| record.abi_layout_revision += 1,
        ];
        assert_eq!(eon_record().validate(), Ok(()));
        for change in changes {
            let mut record = eon_record();
            change(&mut record);
            let error = record.validate().unwrap_err();
            assert!(error.contains("engine stamp disagrees"), "{error}");
            assert_eq!(Provenance::from_json(&record.to_json()), Err(error));
        }
    }

    #[test]
    fn the_json_record_keeps_the_engine_the_unit_and_the_frames() {
        let frames = || {
            let mut batch =
                FrameBatch::from_positions(vec![ndarray::Array2::zeros((1, 3)); 3]).unwrap();
            batch.frame_ids = vec![7, 0, u64::MAX];
            batch.length_unit = Some("angstrom".into());
            batch
        };
        let record = eon_record().with_frames(&frames()).unwrap();
        let value = record.to_json();
        assert_eq!(value["engine_compatibility"], eon_stamp());
        assert_eq!(value["length_unit"], "angstrom");
        assert_eq!(value["frame_ids"], json!([7, 0, u64::MAX]));
        let text = value.to_string();
        let parsed = Provenance::from_json(&serde_json::from_str(&text).unwrap());
        assert_eq!(parsed.as_ref(), Ok(&record));

        let plain = eon_record().to_json();
        for key in ["length_unit", "frame_ids"] {
            assert!(plain.get(key).is_none(), "{key}");
        }

        let mut repeated = frames();
        repeated.frame_ids = vec![7, 7, 1];
        let error = eon_record().with_frames(&repeated).unwrap_err();
        assert!(error.contains("frame IDs must be unique"), "{error}");
        let mut blank = frames();
        blank.length_unit = Some(" ".into());
        let error = eon_record().with_frames(&blank).unwrap_err();
        assert!(error.contains("length unit"), "{error}");

        for (key, wrong) in [
            ("schema", json!("landfold.provenance.v2")),
            ("schema", json!("")),
            ("engine_compatibility", json!("eon")),
            ("length_unit", json!(1)),
            ("frame_ids", json!([0, -1])),
            ("frame_ids", json!("0")),
            ("abi_major", json!(-1)),
            ("abi_minor", json!("1")),
        ] {
            let mut value = value.clone();
            value[key] = wrong;
            assert!(Provenance::from_json(&value).is_err(), "{key}");
        }
    }

    #[test]
    fn a_json_record_without_an_abi_revision_has_the_first_one() {
        let mut record = eon_record();
        record.engine = None;
        let mut value = record.to_json();
        assert_eq!(Provenance::from_json(&value).unwrap().abi_minor, 1);
        for key in ["abi_major", "abi_minor"] {
            value.as_object_mut().unwrap().remove(key);
        }
        let parsed = Provenance::from_json(&value).unwrap();
        assert_eq!((parsed.abi_major, parsed.abi_minor), (1, 0));
    }

    #[test]
    fn eon_engine_stamp_round_trips_stack_floor_fields() {
        let mut stamp = eon_stamp();
        stamp["readconSpecVersion"] = json!(3);
        stamp["readconMinVersion"] = json!("0.14.7");
        stamp["eonSchemaMinVersion"] = json!("0.2.0");
        stamp["rgpycrumbsMinVersion"] = json!("1.10.4");
        stamp["chemparseplotMinVersion"] = json!("1.9.17");
        let compatibility = EngineCompatibility::from_json(&stamp).unwrap();
        assert_eq!(compatibility.readcon_spec_version, Some(3));
        assert_eq!(compatibility.to_json(), stamp);
        stamp["readconSpecVersion"] = json!(0);
        let unset = EngineCompatibility::from_json(&stamp).unwrap();
        assert_eq!(unset.readcon_spec_version, None);
    }

    #[test]
    fn eon_engine_stamp_round_trips_into_landfold_provenance() {
        let compatibility = EngineCompatibility::from_json(&eon_stamp()).unwrap();
        let provenance = Provenance::from_eon_compatibility(
            "run-42",
            "sha256:aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
            &compatibility,
        )
        .unwrap();
        assert_eq!(provenance.engine_id, "eon");
        assert_eq!(provenance.abi_major, 1);
        assert_eq!(provenance.abi_minor, 1);
        assert_eq!(provenance.abi_layout_revision, 3);
        assert_eq!(provenance.dlpack_major, 1);
        assert_eq!(provenance.dlpack_minor, 0);
        assert_eq!(compatibility.to_json(), eon_stamp());
    }

    #[test]
    fn eon_engine_stamp_rejects_wrong_schema() {
        let mut stamp = eon_stamp();
        stamp["schema"] = Value::String("eon.compatibility.v0".into());
        let error = EngineCompatibility::from_json(&stamp).unwrap_err();
        assert!(error.contains("unsupported eOn compatibility schema"));
    }

    #[test]
    fn accepts_a_complete_anneal_engine_provenance_record() {
        let provenance = Provenance::new_with_eindir_revision(
            "run-42",
            "sha256:aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
            "rgpot",
            "rgpot.potentials",
            1,
            0,
            3,
            1,
            0,
            "091c6f7d6ea70821c3374152481fb9500e799af2",
        )
        .expect("complete provenance should be accepted");
        assert_eq!(provenance.schema, PROVENANCE_SCHEMA);
        assert_eq!(provenance.run_id, "run-42");
        assert_eq!(provenance.engine_id, "rgpot");
    }

    #[test]
    fn rejects_rgpot_provenance_without_an_eindir_revision() {
        let error = Provenance::new(
            "run-42",
            "sha256:aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
            "rgpot",
            "rgpot.potentials",
            1,
            0,
            1,
            1,
            0,
        )
        .expect_err("rgpot provenance must identify its eindir source");
        assert!(error.contains("eindir revision"));
    }

    #[test]
    fn rejects_malformed_eindir_revision() {
        let error = Provenance::new_with_eindir_revision(
            "run-42",
            "sha256:aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
            "rgpot",
            "rgpot.potentials",
            1,
            0,
            1,
            1,
            0,
            "not-a-commit",
        )
        .expect_err("provenance must carry a complete commit revision");
        assert!(error.contains("40-digit hexadecimal"));
    }

    #[test]
    fn rejects_a_provenance_record_without_a_digest() {
        let error = Provenance::new("run-42", "", "rgpot", "rgpot.potentials", 1, 0, 1, 1, 0)
            .expect_err("artifact provenance must identify its input");
        assert!(error.contains("input digest"));
    }
}
