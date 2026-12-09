-- Rewrite intra-manual Org links to Sphinx :doc: roles and repo paths to blobs.
function Link(link)
  local document = link.target:match("^([%w_-]+)%.org$")
  if document then
    local label = pandoc.utils.stringify(link.content)
    return pandoc.RawInline("rst", ":doc:`" .. label .. " <" .. document .. ">`")
  end
  local source = link.target:match("^%.%./%.%./(.+)$")
  if source then
    local ref = os.getenv("LANDFOLD_DOC_REF") or "main"
    link.target = "https://github.com/lode-org/landfold/blob/" .. ref .. "/" .. source
  end
  return link
end
