use std::collections::BTreeMap;

const QUIET_MS: i64 = 3_000;
const TYPING_HOLD_MS: i64 = 4_000;
const MAX_BATCH_MS: i64 = 10_000;
const MAX_BATCH_MESSAGES: usize = 32;
const PRIVATE_RETRY_MS: i64 = 60_000;
const MAX_RETRY_MS: i64 = 27 * 60_000;
const GROUP_SESSION_GAP_MS: i64 = 15 * 60_000;

#[derive(Clone)]
pub struct ConversationMessage {
    pub sender_id: i64,
    pub message_id: i64,
    pub sender: String,
    pub username: Option<String>,
    pub timestamp: String,
    pub metadata: String,
    pub text: String,
    pub needs_social_appraisal: bool,
}

pub struct ToolReceipt {
    pub name: String,
    pub arguments: String,
    pub result: String,
}

pub struct ConversationBatch {
    pub chat_id: i64,
    pub messages: Vec<ConversationMessage>,
    pub first_message_at: i64,
    pub silent_reviews: u32,
    pub error_streak: u32,
    pub receipts: Vec<ToolReceipt>,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ReplyGeneration {
    chat_id: i64,
    revision: u64,
}

impl ReplyGeneration {
    pub(crate) fn chat_id(self) -> i64 {
        self.chat_id
    }
}

struct Pending {
    messages: Vec<ConversationMessage>,
    receipts: Vec<ToolReceipt>,
    first_message_at: i64,
    last_message_at: i64,
    typing_until: i64,
    retry_after: i64,
    silent_reviews: u32,
    // Failed attempts in a row. Kept apart from silent_reviews, which counts deliberate silence.
    error_streak: u32,
    // Arrival order, so when several chats are ready at once the oldest goes first.
    sequence: u64,
    // True if this entry was created purely for typing before any message arrived.
    // Prevents returning empty batches from take_ready.
    typing_only: bool,
}

struct GroupSession {
    last_message_at: i64,
    considered: bool,
}

impl Pending {
    fn keep_recent_messages(&mut self) {
        let excess = self.messages.len().saturating_sub(MAX_BATCH_MESSAGES);
        self.messages.drain(..excess);
    }

    fn is_ready(&self, now_ms: i64) -> bool {
        // Never return a batch with zero messages (e.g., typing-only entries).
        if self.messages.is_empty() {
            return false;
        }
        if now_ms < self.retry_after {
            return false;
        }
        if self.messages.len() >= MAX_BATCH_MESSAGES
            || now_ms >= self.first_message_at + MAX_BATCH_MS
        {
            return true;
        }
        now_ms >= self.last_message_at + QUIET_MS && now_ms >= self.typing_until
    }

    /// None for a typing-only entry: there is no batch to wake for.
    fn deadline(&self, now_ms: i64) -> Option<i64> {
        if self.messages.is_empty() {
            return None;
        }
        if self.messages.len() >= MAX_BATCH_MESSAGES {
            return Some(now_ms.max(self.retry_after));
        }
        Some(self.retry_after.max(
            (self.first_message_at + MAX_BATCH_MS)
                .min((self.last_message_at + QUIET_MS).max(self.typing_until)),
        ))
    }
}

#[derive(Default)]
pub struct Conversation {
    pending: BTreeMap<i64, Pending>,
    revisions: BTreeMap<i64, u64>,
    group_sessions: BTreeMap<i64, GroupSession>,
    next_sequence: u64,
}

impl Conversation {
    /// Treat continuous group chatter as one social session. Once Nekora has
    /// considered that session, background messages stay in the journal and
    /// only a direct address pulls her back in before the room goes quiet.
    pub fn should_open_group_turn(
        &mut self,
        chat_id: i64,
        addressed_to_account: bool,
        now_ms: i64,
    ) -> bool {
        let session = self.group_sessions.entry(chat_id).or_insert(GroupSession {
            last_message_at: now_ms,
            considered: false,
        });
        if now_ms.saturating_sub(session.last_message_at) >= GROUP_SESSION_GAP_MS {
            session.considered = false;
        }
        session.last_message_at = now_ms;
        addressed_to_account || !session.considered
    }

    pub fn note_group_participation(&mut self, chat_id: i64, now_ms: i64) {
        if chat_id >= 0 {
            return;
        }
        let session = self.group_sessions.entry(chat_id).or_insert(GroupSession {
            last_message_at: now_ms,
            considered: true,
        });
        session.last_message_at = now_ms;
        session.considered = true;
    }

    /// Invalidate any reply currently being generated for this chat.
    pub fn message_arrived(&mut self, chat_id: i64) {
        let revision = self.revisions.entry(chat_id).or_default();
        *revision = revision.wrapping_add(1);
    }

    /// A private conversation takes precedence over a group turn already being
    /// composed. Let the group wait rather than make a person wait behind it.
    pub fn private_message_arrived(&mut self, chat_id: i64) {
        for (other_chat_id, revision) in &mut self.revisions {
            if *other_chat_id < 0 {
                *revision = revision.wrapping_add(1);
            }
        }
        self.message_arrived(chat_id);
    }

    /// Capture the revision a reply must still match before it can be sent.
    pub fn start_generation(&self, chat_id: i64) -> ReplyGeneration {
        ReplyGeneration {
            chat_id,
            revision: self.revisions.get(&chat_id).copied().unwrap_or_default(),
        }
    }

    pub fn generation_is_current(&self, generation: ReplyGeneration) -> bool {
        self.revisions
            .get(&generation.chat_id)
            .copied()
            .unwrap_or_default()
            == generation.revision
    }

    pub fn push(&mut self, chat_id: i64, message: ConversationMessage, now_ms: i64) {
        let sequence = &mut self.next_sequence;
        let pending = self.pending.entry(chat_id).or_insert_with(|| {
            let seq = *sequence;
            *sequence += 1;
            Pending {
                messages: Vec::new(),
                receipts: Vec::new(),
                first_message_at: now_ms,
                last_message_at: now_ms,
                typing_until: 0,
                retry_after: 0,
                silent_reviews: 0,
                error_streak: 0,
                sequence: seq,
                typing_only: false,
            }
        });
        // If this was a typing-only entry, mark it as having real messages now.
        // Its first_message_at is a typing time; the batch clock starts at this message.
        if pending.typing_only {
            pending.first_message_at = now_ms;
        }
        pending.typing_only = false;
        if pending.retry_after > now_ms {
            pending.retry_after = 0;
        }
        pending.last_message_at = now_ms;
        pending.messages.push(message);
        pending.keep_recent_messages();
    }

    /// Extend a chat's typing hold. A typer with a message already pending extends
    /// it, and so does a typing-only entry: someone typing before their first
    /// message is still mid-thought. Typing never makes a batch ready by itself;
    /// it only delays one that already has messages.
    pub fn note_typing(&mut self, chat_id: i64, sender_id: i64, now_ms: i64) -> bool {
        let sequence = &mut self.next_sequence;
        let pending = self.pending.entry(chat_id).or_insert_with(|| {
            let seq = *sequence;
            *sequence += 1;
            Pending {
                messages: Vec::new(),
                receipts: Vec::new(),
                first_message_at: now_ms,
                last_message_at: now_ms,
                typing_until: 0,
                retry_after: 0,
                silent_reviews: 0,
                error_streak: 0,
                sequence: seq,
                typing_only: true,
            }
        });
        // If we already have messages from this sender, or it's a typing-only
        // entry (no real messages yet), extend the typing hold.
        let has_sender_message = pending.messages.iter().any(|m| m.sender_id == sender_id);
        if !has_sender_message && !pending.typing_only {
            return false;
        }
        pending.typing_until = pending.typing_until.max(now_ms + TYPING_HOLD_MS);
        true
    }

    /// Take a private batch before a ready group batch; within either class, keep
    /// arrival order so one chat cannot starve the others.
    pub fn take_ready(&mut self, now_ms: i64) -> Option<ConversationBatch> {
        let chat_id = self
            .pending
            .iter()
            .filter(|(_, pending)| pending.is_ready(now_ms))
            .min_by_key(|(chat_id, pending)| (**chat_id < 0, pending.sequence))
            .map(|(chat_id, _)| *chat_id)?;
        let pending = self.pending.remove(&chat_id)?; // found via min_by_key, so should exist
        if let Some(session) = self.group_sessions.get_mut(&chat_id) {
            session.considered = true;
        }
        Some(ConversationBatch {
            chat_id,
            messages: pending.messages,
            first_message_at: pending.first_message_at,
            silent_reviews: pending.silent_reviews,
            error_streak: pending.error_streak,
            receipts: pending.receipts,
        })
    }

    /// Put an interrupted turn back behind any messages that arrived while it
    /// was being generated.
    pub fn restore(&mut self, batch: ConversationBatch, now_ms: i64) {
        let sequence = self.next_sequence;
        self.next_sequence += 1;
        match self.pending.entry(batch.chat_id) {
            std::collections::btree_map::Entry::Vacant(entry) => {
                let pending = entry.insert(Pending {
                    messages: batch.messages,
                    receipts: batch.receipts,
                    first_message_at: batch.first_message_at,
                    last_message_at: now_ms,
                    typing_until: 0,
                    retry_after: now_ms + QUIET_MS,
                    silent_reviews: batch.silent_reviews,
                    error_streak: batch.error_streak,
                    sequence,
                    typing_only: false,
                });
                pending.keep_recent_messages();
            }
            std::collections::btree_map::Entry::Occupied(mut entry) => {
                let pending = entry.get_mut();
                let batch_has_messages = !batch.messages.is_empty();
                pending.messages.splice(0..0, batch.messages);
                pending.receipts.splice(0..0, batch.receipts);
                if pending.typing_only && batch_has_messages {
                    // A typing-only entry's first_message_at is a typing time, not a message time.
                    pending.first_message_at = batch.first_message_at;
                    pending.typing_only = false;
                } else {
                    pending.first_message_at = pending.first_message_at.min(batch.first_message_at);
                }
                pending.silent_reviews = pending.silent_reviews.max(batch.silent_reviews);
                pending.error_streak = pending.error_streak.max(batch.error_streak);
                pending.keep_recent_messages();
            }
        }
    }

    /// Retry backend failures without counting them as deliberate silence.
    ///
    /// Uses exponential backoff (like `defer_after_silence`) instead of a fixed
    /// interval, so repeated failures gradually back off toward the heartbeat
    /// interval rather than hammering Telegram at a constant rate.
    pub fn retry_after_error(&mut self, mut batch: ConversationBatch, now_ms: i64) {
        let chat_id = batch.chat_id;
        batch.error_streak = batch.error_streak.saturating_add(1);
        let had_pending = self.pending.contains_key(&chat_id);
        self.restore(batch, now_ms);
        if !had_pending {
            if let Some(pending) = self.pending.get_mut(&chat_id) {
                pending.retry_after = now_ms + Self::calc_retry_after(pending.error_streak);
            }
        }
    }

    fn calc_retry_after(error_streak: u32) -> i64 {
        const BASE: i64 = 60_000;  // 60s base
        const MAX: i64 = 27 * 60_000;  // 27min max
        // Multiplier: 2^(error_streak-1), capped at 30 to avoid overflow
        let exponent = error_streak.saturating_sub(1).min(30);
        let multiplier = 1_i64.checked_shl(exponent).unwrap_or(i64::MAX);
        BASE.saturating_mul(multiplier).min(MAX)
    }

    /// Keep a deliberately unanswered batch alive. Repeated silence backs off
    /// to the normal heartbeat interval instead of spinning or forgetting it.
    pub fn defer_after_silence(&mut self, mut batch: ConversationBatch, now_ms: i64) {
        if batch.chat_id < 0 {
            return;
        }
        batch.silent_reviews = batch.silent_reviews.saturating_add(1);
        // A deliberate silence completes the attempt, so it ends any failure streak.
        batch.error_streak = 0;
        let base = PRIVATE_RETRY_MS;
        let multiplier = 1_i64
            .checked_shl(batch.silent_reviews.saturating_sub(1).min(30))
            .unwrap_or(i64::MAX);
        let retry_after = now_ms + base.saturating_mul(multiplier).min(MAX_RETRY_MS);
        let sequence = self.next_sequence;
        self.next_sequence += 1;
        match self.pending.entry(batch.chat_id) {
            std::collections::btree_map::Entry::Vacant(entry) => {
                let pending = entry.insert(Pending {
                    messages: batch.messages,
                    receipts: batch.receipts,
                    first_message_at: batch.first_message_at,
                    last_message_at: now_ms,
                    typing_until: 0,
                    retry_after,
                    silent_reviews: batch.silent_reviews,
                    error_streak: batch.error_streak,
                    sequence,
                    typing_only: false,
                });
                pending.keep_recent_messages();
            }
            std::collections::btree_map::Entry::Occupied(mut entry) => {
                let pending = entry.get_mut();
                let batch_has_messages = !batch.messages.is_empty();
                pending.messages.splice(0..0, batch.messages);
                pending.receipts.splice(0..0, batch.receipts);
                if pending.typing_only && batch_has_messages {
                    // A typing-only entry's first_message_at is a typing time, not a message time.
                    pending.first_message_at = batch.first_message_at;
                    pending.typing_only = false;
                } else {
                    pending.first_message_at = pending.first_message_at.min(batch.first_message_at);
                }
                pending.silent_reviews = pending.silent_reviews.max(batch.silent_reviews);
                pending.keep_recent_messages();
            }
        }
    }

    /// Remove and return whatever is pending for one chat, ready or not. Used for
    /// the post-batch grace: fold in anything the person sent while she waited.
    pub fn drain_chat(&mut self, chat_id: i64) -> Vec<ConversationMessage> {
        self.pending
            .remove(&chat_id)
            .map(|pending| pending.messages)
            .unwrap_or_default()
    }

    pub fn has_pending_private(&self) -> bool {
        self.pending
            .iter()
            .any(|(chat_id, pending)| *chat_id > 0 && !pending.messages.is_empty())
    }

    pub fn next_private_deadline(&self, now_ms: i64) -> Option<i64> {
        self.pending
            .iter()
            .filter(|(chat_id, _)| **chat_id > 0)
            .filter_map(|(_, pending)| pending.deadline(now_ms))
            .min()
    }

    /// When the loop must next wake to check for a ready batch, or -1 when empty.
    pub fn next_deadline(&self, now_ms: i64) -> i64 {
        self.pending
            .values()
            .filter_map(|pending| pending.deadline(now_ms))
            .min()
            .unwrap_or(-1)
    }
}

fn append_limited(text: &str, max_bytes: usize, parts: &mut Vec<String>) {
    if text.is_empty() || max_bytes == 0 {
        return;
    }
    let mut start = 0;
    while text.len() - start > max_bytes {
        let mut limit = start + max_bytes;
        while limit > start && !text.is_char_boundary(limit) {
            limit -= 1;
        }
        // Prefer to break on a newline, then a space, so a bubble ends on a word.
        let window = &text[start..limit];
        let mut cut = window
            .rfind('\n')
            .or_else(|| window.rfind(' '))
            .map(|offset| start + offset)
            .filter(|&cut| cut > start)
            .unwrap_or(limit);
        // A single word longer than the limit has no break; force one at the next
        // char boundary so we still make progress.
        if cut <= start {
            cut = start + 1;
            while cut < text.len() && !text.is_char_boundary(cut) {
                cut += 1;
            }
        }
        parts.push(text[start..cut].to_string());
        start = cut;
        if text[start..].starts_with([' ', '\n']) {
            start += 1;
        }
    }
    if start < text.len() {
        parts.push(text[start..].to_string());
    }
}

/// Split one reply into the bubbles it should arrive as: on blank lines, but
/// never inside a ``` fence, and never a bubble longer than `max_bytes`.
pub fn split_message(text: &str, max_bytes: usize) -> Vec<String> {
    let mut parts = Vec::new();
    if text.is_empty() {
        return parts;
    }
    let bytes = text.as_bytes();
    let mut start = 0;
    let mut position = 0;
    let mut in_code_fence = false;
    while position < bytes.len() {
        if bytes[position..].starts_with(b"```") {
            in_code_fence = !in_code_fence;
            position += 3;
            continue;
        }
        if !in_code_fence && bytes[position] == b'\n' && bytes.get(position + 1) == Some(&b'\n') {
            append_limited(&text[start..position], max_bytes, &mut parts);
            position += 2;
            start = position;
            continue;
        }
        position += 1;
    }
    append_limited(&text[start..], max_bytes, &mut parts);
    parts
}

#[cfg(test)]
mod tests {
    use super::*;

    fn message(sender_id: i64, text: &str) -> ConversationMessage {
        ConversationMessage {
            sender_id,
            message_id: 1,
            sender: "someone".into(),
            username: None,
            timestamp: "2026-01-01T00:00:00Z".into(),
            metadata: String::new(),
            text: text.into(),
            needs_social_appraisal: true,
        }
    }

    #[test]
    fn a_burst_becomes_one_batch_after_the_quiet_window() {
        let mut conversation = Conversation::default();
        conversation.push(7, message(1, "hi"), 0);
        conversation.push(7, message(1, "you there?"), 500);
        assert!(conversation.take_ready(1_000).is_none()); // still inside the quiet gap
        let batch = conversation.take_ready(4_000).expect("ready after quiet");
        assert_eq!(batch.chat_id, 7);
        assert_eq!(batch.messages.len(), 2);
    }

    #[test]
    fn grace_folds_a_late_message_into_the_same_reply() {
        let mut conversation = Conversation::default();
        conversation.push(7, message(1, "hey"), 0);
        // the burst goes quiet and is taken as a batch
        let batch = conversation.take_ready(4_000).expect("ready after quiet");
        assert_eq!(batch.messages.len(), 1);
        // during the response grace the person is still typing and sends more
        conversation.push(7, message(1, "wait, also this"), 4_500);
        // draining pulls that late line so it joins the reply she's about to make
        let late = conversation.drain_chat(7);
        assert_eq!(late.len(), 1);
        assert_eq!(late[0].text, "wait, also this");
        // and nothing is left pending for that chat afterwards
        assert!(conversation.drain_chat(7).is_empty());
    }

    #[test]
    fn typing_defers_readiness() {
        let mut conversation = Conversation::default();
        conversation.push(7, message(1, "wait"), 0);
        assert!(conversation.note_typing(7, 1, 3_500));
        assert!(conversation.take_ready(4_000).is_none()); // held by typing_until
        assert!(conversation.take_ready(8_000).is_some());
    }

    #[test]
    fn typing_only_entry_does_not_force_an_early_batch() {
        let mut conversation = Conversation::default();
        // typing before any message creates a typing-only entry
        assert!(conversation.note_typing(42, 1, 1_000));
        // typing alone is never a batch
        assert!(conversation.take_ready(10_000).is_none());
        // the first real message arrives much later; its quiet window starts there
        conversation.push(42, message(1, "hello"), 30_000);
        assert!(conversation.take_ready(31_000).is_none());
        assert!(conversation.take_ready(30_000 + QUIET_MS).is_some());
    }

    #[test]
    fn restore_onto_typing_only_entry_takes_batch_first_message_time() {
        let mut conversation = Conversation::default();
        assert!(conversation.note_typing(42, 1, 1_000));
        let batch = ConversationBatch {
            chat_id: 42,
            messages: vec![message(1, "hello")],
            first_message_at: 20_000,
            silent_reviews: 0,
            error_streak: 0,
            receipts: Vec::new(),
        };
        conversation.restore(batch, 20_500);
        let ready = conversation
            .take_ready(20_500)
            .expect("restored batch is ready");
        assert_eq!(ready.first_message_at, 20_000);
    }

    #[test]
    fn defer_onto_typing_only_entry_takes_batch_first_message_time() {
        let mut conversation = Conversation::default();
        assert!(conversation.note_typing(42, 1, 1_000));
        let batch = ConversationBatch {
            chat_id: 42,
            messages: vec![message(1, "hello")],
            first_message_at: 20_000,
            silent_reviews: 0,
            error_streak: 0,
            receipts: Vec::new(),
        };
        conversation.defer_after_silence(batch, 20_500);
        let ready = conversation
            .take_ready(20_500)
            .expect("deferred batch is ready");
        assert_eq!(ready.first_message_at, 20_000);
    }

    #[test]
    fn splits_on_blank_lines_but_keeps_code_fences_whole() {
        let parts = split_message("first thought\n\nsecond thought", 4096);
        assert_eq!(parts, vec!["first thought", "second thought"]);

        let fenced = "```\nline one\n\nline two\n```";
        assert_eq!(split_message(fenced, 4096), vec![fenced]);
    }

    #[test]
    fn a_long_line_is_broken_on_a_space_within_the_byte_cap() {
        let parts = split_message("aaaa bbbb cccc", 6);
        assert!(parts.iter().all(|p| p.len() <= 6), "{parts:?}");
        assert_eq!(parts.concat().replace(' ', ""), "aaaabbbbcccc");
    }

    #[test]
    fn new_message_invalidates_generation_before_old_result_returns() {
        let mut conversation = Conversation::default();
        let generation = conversation.start_generation(7);

        conversation.message_arrived(7);

        assert!(!conversation.generation_is_current(generation));
    }

    #[test]
    fn new_message_stops_remaining_reply_chunks() {
        let mut conversation = Conversation::default();
        let generation = conversation.start_generation(7);
        let parts = split_message("first\n\nsecond\n\nthird", 4096);
        let mut sent = Vec::new();

        for part in &parts {
            if !conversation.generation_is_current(generation) {
                break;
            }
            sent.push(part.as_str());
            if sent.len() == 1 {
                conversation.message_arrived(7);
            }
        }

        assert_eq!(sent, vec!["first"]);
    }

    #[test]
    fn new_message_during_typing_delay_blocks_pending_chunk() {
        let mut conversation = Conversation::default();
        let generation = conversation.start_generation(7);
        assert!(conversation.generation_is_current(generation));

        // The cancellable delay wakes on the incoming message; this is the
        // guard checked again immediately before send_message.
        conversation.message_arrived(7);

        assert!(!conversation.generation_is_current(generation));
    }

    #[test]
    fn retry_after_error_escalates_with_each_failure() {
        let mut conversation = Conversation::default();
        let mut batch = ConversationBatch {
            chat_id: 42,
            messages: vec![message(1, "hello")],
            first_message_at: 0,
            silent_reviews: 0,
            error_streak: 0,
            receipts: Vec::new(),
        };
        let mut now = 1_000;
        // Each consecutive failure doubles the wait: 60s, 120s, 240s.
        for expected_wait in [60_000, 120_000, 240_000] {
            conversation.retry_after_error(batch, now);
            assert_eq!(conversation.next_deadline(now), now + expected_wait);
            now += expected_wait;
            batch = conversation
                .take_ready(now)
                .expect("ready once the backoff elapses");
        }
        assert_eq!(batch.silent_reviews, 0, "failures must not count as silence");
    }

    #[test]
    fn uninterrupted_reply_keeps_chunks_in_order() {
        let conversation = Conversation::default();
        let generation = conversation.start_generation(7);
        let parts = split_message("first\n\nsecond\n\nthird", 4096);
        let sent: Vec<_> = parts
            .iter()
            .filter(|_| conversation.generation_is_current(generation))
            .map(String::as_str)
            .collect();

        assert_eq!(sent, vec!["first", "second", "third"]);
    }
}
