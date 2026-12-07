//! Versioned result-schema identifiers shared by language bindings and tools.

/// Schema identifier for embedding results.
pub const EMBEDDING_SCHEMA: &str = "landfold.embedding.v1";
/// Schema identifier for free-energy surface results.
pub const FES_SCHEMA: &str = "landfold.fes.v1";
/// Comment-header prefix carrying the FES schema version in CSV output.
pub const FES_CSV_SCHEMA_HEADER: &str = "# landfold-schema: ";
/// Comment-header prefix carrying the thermal energy scale `kT` in CSV output.
pub const FES_CSV_KT_HEADER: &str = "# landfold-kt: ";
/// Comment-header prefix carrying compact JSON provenance in CSV output.
pub const FES_CSV_PROVENANCE_HEADER: &str = "# landfold-provenance: ";
/// Schema identifier for out-of-sample projection results.
pub const PROJECTION_SCHEMA: &str = "landfold.projection.v1";

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn schemas_are_versioned() {
        for schema in [EMBEDDING_SCHEMA, FES_SCHEMA, PROJECTION_SCHEMA] {
            assert!(schema.ends_with(".v1"));
        }
    }
}
