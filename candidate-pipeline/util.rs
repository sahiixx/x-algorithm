/// Extract the short type name (last segment after `::`) from a full type name string.
pub fn short_type_name(full: &'static str) -> &'static str {
    full.rsplit("::").next().unwrap_or(full)
}
