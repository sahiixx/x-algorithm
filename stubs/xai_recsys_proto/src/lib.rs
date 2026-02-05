// Stub crate - internal X dependency not included in open source release

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Default)]
#[repr(usize)]
pub enum ActionName {
    #[default]
    ServerTweetFav = 0,
    ServerTweetReply = 1,
    ServerTweetRetweet = 2,
    ClientTweetPhotoExpand = 3,
    ClientTweetClick = 4,
    ClientTweetClickProfile = 5,
    ClientTweetVideoQualityView = 6,
    ClientTweetShare = 7,
    ClientTweetClickSendViaDirectMessage = 8,
    ClientTweetShareViaCopyLink = 9,
    ClientTweetRecapDwelled = 10,
    ServerTweetQuote = 11,
    ClientQuotedTweetClick = 12,
    ClientTweetFollowAuthor = 13,
    ClientTweetNotInterestedIn = 14,
    ClientTweetBlockAuthor = 15,
    ClientTweetMuteAuthor = 16,
    ClientTweetReport = 17,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Default)]
#[repr(usize)]
pub enum ContinuousActionName {
    #[default]
    DwellTime = 0,
}

#[derive(Clone, Debug, Default)]
pub struct TweetInfo {
    pub tweet_id: u64,
    pub author_id: u64,
    pub in_reply_to_tweet_id: u64,
}

#[derive(Clone, Debug, Default)]
pub struct PredictNextActionsResponse {
    pub distribution_sets: Vec<DistributionSet>,
}

#[derive(Clone, Debug, Default)]
pub struct DistributionSet {
    pub candidate_distributions: Vec<CandidateDistribution>,
}

#[derive(Clone, Debug, Default)]
pub struct CandidateDistribution {
    pub candidate: Option<TweetInfo>,
    pub top_log_probs: Vec<f32>,
    pub continuous_actions_values: Vec<f32>,
}

#[derive(Clone, Debug, Default)]
pub struct UserActionSequence {
    pub user_id: u64,
    pub metadata: Option<UserActionSequenceMeta>,
    pub user_actions_data: Option<UserActionSequenceDataContainer>,
    pub masks: Vec<Mask>,
}

#[derive(Clone, Debug, Default)]
pub struct UserActionSequenceDataContainer {
    pub data: Option<user_action_sequence_data_container::Data>,
}

pub mod user_action_sequence_data_container {
    use super::*;

    #[derive(Clone, Debug)]
    pub enum Data {
        OrderedAggregatedUserActionsList(AggregatedUserActionList),
    }
}

#[derive(Clone, Debug, Default)]
pub struct UserActionSequenceMeta {
    pub length: u64,
    pub first_sequence_time: u64,
    pub last_sequence_time: u64,
    pub last_modified_epoch_ms: u64,
    pub previous_kafka_publish_epoch_ms: u64,
}

#[derive(Clone, Debug, Default)]
pub struct AggregatedUserActionList {
    pub aggregated_user_actions: Vec<AggregatedUserAction>,
    pub aggregation_provider: String,
    pub aggregation_time_ms: u64,
}

#[derive(Clone, Debug, Default)]
pub struct AggregatedUserAction {
    pub tweet_id: u64,
    pub author_id: u64,
}

#[derive(Clone, Debug, Default)]
pub struct Mask {
    pub mask_type: i32,
    pub mask: Vec<bool>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Default)]
#[repr(i32)]
pub enum MaskType {
    #[default]
    NewEvent = 0,
}
