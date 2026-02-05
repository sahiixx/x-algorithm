// Stub crate - internal X dependency not included in open source release

/// A lightweight post representation used in the in-network post store.
#[derive(Clone, Copy, Debug, Default)]
pub struct LightPost {
    pub post_id: i64,
    pub author_id: i64,
    pub created_at: i64,
    pub in_reply_to_post_id: Option<i64>,
    pub in_reply_to_user_id: Option<i64>,
    pub is_retweet: bool,
    pub is_reply: bool,
    pub source_post_id: Option<i64>,
    pub source_user_id: Option<i64>,
    pub has_video: bool,
    pub conversation_id: Option<i64>,
}

#[derive(Clone, Debug, Default)]
pub struct TweetDeleteEvent {
    pub post_id: i64,
    pub deleted_at: i64,
}

#[derive(Clone, Debug, Default)]
pub struct TweetCreateEvent {
    pub post_id: i64,
    pub author_id: i64,
    pub created_at: i64,
    pub in_reply_to_post_id: Option<i64>,
    pub in_reply_to_user_id: Option<i64>,
    pub is_retweet: bool,
    pub is_reply: bool,
    pub source_post_id: Option<i64>,
    pub source_user_id: Option<i64>,
    pub has_video: bool,
    pub conversation_id: Option<i64>,
}

#[derive(Clone, Debug, Default)]
pub struct GetInNetworkPostsRequest {
    pub user_id: u64,
    pub following_user_ids: Vec<u64>,
    pub max_results: u32,
    pub exclude_tweet_ids: Vec<u64>,
    pub algorithm: String,
    pub debug: bool,
    pub is_video_request: bool,
}

#[derive(Clone, Debug, Default)]
pub struct GetInNetworkPostsResponse {
    pub posts: Vec<LightPost>,
}

#[derive(Clone, Debug, Default)]
pub struct InNetworkEvent {
    pub event_variant: Option<in_network_event::EventVariant>,
}

impl InNetworkEvent {
    pub fn encode_to_vec(&self) -> Vec<u8> {
        vec![]
    }

    pub fn decode(_buf: &[u8]) -> Result<Self, prost::DecodeError> {
        Ok(Self::default())
    }
}

pub mod in_network_event {
    use super::*;

    #[derive(Clone, Debug)]
    pub enum EventVariant {
        TweetCreateEvent(TweetCreateEvent),
        TweetDeleteEvent(TweetDeleteEvent),
    }
}

pub mod in_network_posts_service_server {
    use super::*;
    use tonic::{Request, Response, Status};

    #[tonic::async_trait]
    pub trait InNetworkPostsService: Send + Sync + 'static {
        async fn get_in_network_posts(
            &self,
            request: Request<GetInNetworkPostsRequest>,
        ) -> Result<Response<GetInNetworkPostsResponse>, Status>;
    }

    pub struct InNetworkPostsServiceServer<T> {
        inner: T,
    }

    impl<T: InNetworkPostsService> InNetworkPostsServiceServer<T> {
        pub fn new(inner: T) -> Self {
            Self { inner }
        }

        pub fn accept_compressed(self, _encoding: tonic::codec::CompressionEncoding) -> Self {
            self
        }

        pub fn send_compressed(self, _encoding: tonic::codec::CompressionEncoding) -> Self {
            self
        }
    }

    impl<T: InNetworkPostsService> tonic::server::NamedService for InNetworkPostsServiceServer<T> {
        const NAME: &'static str = "thunder.InNetworkPostsService";
    }

    impl<T: InNetworkPostsService> tower::Service<http::Request<tonic::body::BoxBody>>
        for InNetworkPostsServiceServer<T>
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

pub mod in_network_posts_service_client {
    use super::*;
    use tonic::{Request, Response, Status};

    #[derive(Clone, Debug)]
    pub struct InNetworkPostsServiceClient<T> {
        _inner: T,
    }

    impl<T> InNetworkPostsServiceClient<T>
    where
        T: Clone,
    {
        pub fn new(inner: T) -> Self {
            Self { _inner: inner }
        }

        pub async fn get_in_network_posts(
            &mut self,
            _request: impl tonic::IntoRequest<GetInNetworkPostsRequest>,
        ) -> Result<Response<GetInNetworkPostsResponse>, Status> {
            Ok(Response::new(GetInNetworkPostsResponse::default()))
        }
    }
}
