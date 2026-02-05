// Stub crate - internal X dependency not included in open source release

use std::collections::HashMap;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Default)]
#[repr(i32)]
pub enum ServedType {
    #[default]
    Unknown = 0,
    ForYouInNetwork = 1,
    ForYouPhoenixRetrieval = 2,
}

#[derive(Clone, Debug, Default)]
pub struct ScoredPost {
    pub tweet_id: u64,
    pub author_id: u64,
    pub retweeted_tweet_id: u64,
    pub retweeted_user_id: u64,
    pub in_reply_to_tweet_id: u64,
    pub score: f32,
    pub in_network: bool,
    pub served_type: i32,
    pub last_scored_timestamp_ms: u64,
    pub prediction_request_id: u64,
    pub ancestors: Vec<u64>,
    pub screen_names: HashMap<u64, String>,
    pub visibility_reason: Option<VisibilityReason>,
}

#[derive(Clone, Debug, Default)]
pub struct VisibilityReason {
    pub reason: String,
}

impl<T: std::fmt::Debug> From<T> for VisibilityReason
where
    T: Into<VisibilityReasonInner>,
{
    fn from(_value: T) -> Self {
        VisibilityReason::default()
    }
}

// Helper type to avoid blanket impl conflicts
pub struct VisibilityReasonInner;

#[derive(Clone, Debug, Default)]
pub struct ScoredPostsResponse {
    pub scored_posts: Vec<ScoredPost>,
}

#[derive(Clone, Debug, Default)]
pub struct ScoredPostsQuery {
    pub viewer_id: i64,
    pub client_app_id: i32,
    pub country_code: String,
    pub language_code: String,
    pub seen_ids: Vec<i64>,
    pub served_ids: Vec<i64>,
    pub in_network_only: bool,
    pub is_bottom_request: bool,
    pub bloom_filter_entries: Vec<ImpressionBloomFilterEntry>,
}

#[derive(Clone, Debug, Default)]
pub struct ImpressionBloomFilterEntry {
    pub data: Vec<u8>,
}

pub const FILE_DESCRIPTOR_SET: &[u8] = &[];

pub mod scored_posts_service_server {
    use super::*;
    use tonic::{Request, Response, Status};

    #[tonic::async_trait]
    pub trait ScoredPostsService: Send + Sync + 'static {
        async fn get_scored_posts(
            &self,
            request: Request<ScoredPostsQuery>,
        ) -> Result<Response<ScoredPostsResponse>, Status>;
    }

    pub struct ScoredPostsServiceServer<T> {
        inner: T,
    }

    impl<T: ScoredPostsService> ScoredPostsServiceServer<T> {
        pub fn new(inner: T) -> Self {
            Self { inner }
        }

        pub fn max_decoding_message_size(self, _size: usize) -> Self {
            self
        }

        pub fn max_encoding_message_size(self, _size: usize) -> Self {
            self
        }

        pub fn accept_compressed(self, _encoding: tonic::codec::CompressionEncoding) -> Self {
            self
        }

        pub fn send_compressed(self, _encoding: tonic::codec::CompressionEncoding) -> Self {
            self
        }
    }

    impl<T: ScoredPostsService> tonic::server::NamedService for ScoredPostsServiceServer<T> {
        const NAME: &'static str = "home_mixer.ScoredPostsService";
    }

    impl<T: ScoredPostsService> tower::Service<http::Request<tonic::body::BoxBody>>
        for ScoredPostsServiceServer<T>
    {
        type Response = http::Response<tonic::body::BoxBody>;
        type Error = std::convert::Infallible;
        type Future = std::pin::Pin<
            Box<dyn std::future::Future<Output = Result<Self::Response, Self::Error>> + Send>,
        >;

        fn poll_ready(
            &mut self,
            _cx: &mut std::task::Context<'_>,
        ) -> std::task::Poll<Result<(), Self::Error>> {
            std::task::Poll::Ready(Ok(()))
        }

        fn call(&mut self, _req: http::Request<tonic::body::BoxBody>) -> Self::Future {
            Box::pin(async {
                Ok(http::Response::builder()
                    .body(tonic::body::empty_body())
                    .unwrap())
            })
        }
    }
}
