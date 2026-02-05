// Stub proc-macro crate - internal X dependency not included in open source release
use proc_macro::TokenStream;

#[proc_macro_attribute]
pub fn main(_attr: TokenStream, item: TokenStream) -> TokenStream {
    item
}

#[proc_macro_attribute]
pub fn receive_stats(_attr: TokenStream, item: TokenStream) -> TokenStream {
    item
}
