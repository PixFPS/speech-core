//! Data shared by every app: timed words, transcript rows and cloud API profiles.
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct WordTiming {
    pub start: f64,
    pub end: f64,
    pub text: String,
    #[serde(default)]
    pub probability: Option<f32>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TranscriptRow {
    pub start: f64,
    pub end: f64,
    pub text: String,
    pub speaker: usize,
    pub source: String,
    pub needs_review: bool,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub words: Vec<WordTiming>,
}

/// An OpenAI-compatible transcription endpoint. The key is never serialized.
#[derive(Clone, Serialize, Deserialize)]
pub struct ApiProfile {
    pub name: String,
    pub base_url: String,
    #[serde(skip)]
    pub api_key: String,
    pub model: String,
}

impl std::fmt::Debug for ApiProfile {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ApiProfile").finish_non_exhaustive()
    }
}

/// Letters and marks of scripts written without spaces between words: Chinese, Japanese,
/// Thai, Lao, Khmer and Burmese.
pub fn is_spaceless(c: char) -> bool {
    matches!(c,
        '\u{3005}'..='\u{3007}' | '\u{3041}'..='\u{309F}' | '\u{30A1}'..='\u{30FA}' | '\u{30FC}'..='\u{30FF}'
        | '\u{31F0}'..='\u{31FF}' | '\u{3400}'..='\u{4DBF}' | '\u{4E00}'..='\u{9FFF}' | '\u{F900}'..='\u{FAFF}'
        | '\u{FF66}'..='\u{FF9F}' | '\u{20000}'..='\u{3FFFF}'
        | '\u{0E01}'..='\u{0E3A}' | '\u{0E40}'..='\u{0E4E}' | '\u{0E81}'..='\u{0ECE}' | '\u{0EDC}'..='\u{0EDF}'
        | '\u{1000}'..='\u{103F}' | '\u{1050}'..='\u{109D}' | '\u{1780}'..='\u{17D3}')
}

/// Marks and small letters that belong to the letter before them.
fn joins_letter_before(c: char) -> bool {
    matches!(c,
        '\u{3005}' | '\u{3041}' | '\u{3043}' | '\u{3045}' | '\u{3047}' | '\u{3049}' | '\u{3063}' | '\u{3083}' | '\u{3085}'
        | '\u{3087}' | '\u{308E}' | '\u{3099}'..='\u{309E}' | '\u{30A1}' | '\u{30A3}' | '\u{30A5}' | '\u{30A7}' | '\u{30A9}'
        | '\u{30C3}' | '\u{30E3}' | '\u{30E5}' | '\u{30E7}' | '\u{30EE}' | '\u{30FC}'..='\u{30FE}' | '\u{31F0}'..='\u{31FF}'
        | '\u{FF67}'..='\u{FF70}' | '\u{FF9E}' | '\u{FF9F}' | '\u{0E30}'..='\u{0E3A}' | '\u{0E45}'..='\u{0E4E}'
        | '\u{0EB0}'..='\u{0EBC}' | '\u{0EC8}'..='\u{0ECE}' | '\u{102B}'..='\u{103E}' | '\u{17B4}'..='\u{17D3}')
}

/// Whether `next` can start a new word right after `before`, without a space between them.
pub fn starts_word(before: char, next: char) -> bool {
    if is_spaceless(next) { !joins_letter_before(next) } else { is_spaceless(before) && next.is_alphanumeric() }
}

/// Whether two words belong together without a space, unless one was noted.
fn runs_on(line: &str, word: &str) -> bool {
    line.ends_with(is_spaceless) || word.starts_with(is_spaceless) || line.ends_with(['。', '、', '！', '？', '，', '」'])
}

/// A word that follows a space. The space is noted in it where [`push_word`] would leave it out.
pub fn after_space(before: &str, word: &str) -> String {
    if !before.is_empty() && runs_on(before, word) { format!(" {word}") } else { word.to_string() }
}

/// Splits text into words: at spaces, and in scripts without spaces also between letters.
pub fn split_words(text: &str) -> Vec<String> {
    let mut words: Vec<String> = Vec::new();
    for part in text.split_whitespace() {
        let mut word = String::new();
        let mut first = true;
        for c in part.chars() {
            if word.chars().next_back().is_some_and(|before| starts_word(before, c)) {
                let done = std::mem::take(&mut word);
                words.push(if std::mem::take(&mut first) { after_space(words.last().map_or("", |w| w), &done) } else { done });
            }
            word.push(c);
        }
        words.push(if first { after_space(words.last().map_or("", |w| w), &word) } else { word });
    }
    words
}

/// Adds the next word to a line, with a space unless its script has none.
pub fn push_word(line: &mut String, word: &str) {
    let text = word.trim();
    if !line.is_empty() && (!runs_on(line, text) || word.starts_with(char::is_whitespace)) {
        line.push(' ');
    }
    line.push_str(text);
}

pub fn join_words(words: &[WordTiming]) -> String {
    let mut line = String::new();
    words.iter().for_each(|w| push_word(&mut line, &w.text));
    line
}

#[test]
fn split_words_join_back_into_the_same_text() {
    for (text, count) in [
        ("costs .5 percent", 3), ("これはNASAです", 6), ("今日は 元気。はい", 7), ("I love 東京 very much", 6),
        ("カード 3時", 4), ("สวัสดี ครับ", 7), ("元気。 Hello", 3), ("(東京 (大阪)", 6), ("東京」と「大阪", 5),
        ("한국어 문장", 2), ("会議👍 ok", 3), ("", 0),
    ] {
        let words = split_words(text);
        let mut line = String::new();
        words.iter().for_each(|w| push_word(&mut line, w));
        assert_eq!(line, text, "{words:?}");
        assert_eq!(words.len(), count, "{words:?}");
    }
}
