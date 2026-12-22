//! Word packs: names and terms a recognizer tends to misspell, with how each one
//! sounds and what it is. Any number of packs can be combined for one transcription.
//!
//! Packs work on the recognized words, so they behave the same with every engine,
//! including those that take no prompt. A word is replaced when it was heard as
//! one of the listed spellings, or when it sounds like the listed pronunciation
//! and isn't an everyday English word. Spellings that are often right as they are
//! can be listed as `maybe`: they are only replaced when the words around them fit.
use crate::{engines::AsrSegment, types::WordTiming};
use anyhow::{ensure, Context, Result};
use serde::{Deserialize, Deserializer, Serialize};
use std::collections::{HashMap, HashSet};
use std::sync::OnceLock;

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct WordPack {
    pub name: String,
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub description: String,
    /// Clues for every `maybe` in the pack, on top of each word's own `near`.
    #[serde(default, deserialize_with = "one_or_many", skip_serializing_if = "Vec::is_empty")]
    pub near: Vec<String>,
    /// Signs, for the whole pack, that a `maybe` was meant literally.
    #[serde(default, deserialize_with = "one_or_many", skip_serializing_if = "Vec::is_empty")]
    pub not_near: Vec<String>,
    pub words: Vec<PackWord>,
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct PackWord {
    /// The correct spelling, as it should appear in the transcript.
    pub word: String,
    /// Pronunciations written the way they sound, such as `fair-uh`.
    #[serde(default, deserialize_with = "one_or_many", skip_serializing_if = "Vec::is_empty")]
    pub sounds_like: Vec<String>,
    /// Wrong spellings to replace every time.
    #[serde(default, deserialize_with = "one_or_many", skip_serializing_if = "Vec::is_empty")]
    pub heard_as: Vec<String>,
    /// Wrong spellings that can also be meant literally. Replaced only next to a clue.
    #[serde(default, deserialize_with = "one_or_many", skip_serializing_if = "Vec::is_empty")]
    pub maybe: Vec<String>,
    /// Clues for `maybe`: words said close by, or with `_` in place of the word itself,
    /// what comes right before or after it, such as `shooting _`.
    #[serde(default, deserialize_with = "one_or_many", skip_serializing_if = "Vec::is_empty")]
    pub near: Vec<String>,
    /// Written like `near`. Any of these means `maybe` was meant literally.
    #[serde(default, deserialize_with = "one_or_many", skip_serializing_if = "Vec::is_empty")]
    pub not_near: Vec<String>,
    /// What the word is. For people and other tools; it doesn't affect matching.
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub context: String,
}

/// Packs are written by hand, so `"sounds_like": "fair-uh"` works like a list of one.
fn one_or_many<'de, D: Deserializer<'de>>(d: D) -> Result<Vec<String>, D::Error> {
    #[derive(Deserialize)]
    #[serde(untagged)]
    enum Text { One(String), Many(Vec<String>) }
    Ok(match Text::deserialize(d)? {
        Text::One(s) => vec![s],
        Text::Many(v) => v,
    })
}

impl WordPack {
    pub fn from_json(raw: &str) -> Result<Self> {
        // Notepad and PowerShell can start a file with a byte order mark.
        let pack: Self = serde_json::from_str(raw.trim_start_matches('\u{feff}')).context("Not a valid word pack")?;
        ensure!(!pack.name.trim().is_empty(), "The word pack has no name");
        ensure!(!pack.words.is_empty(), "The word pack has no words");
        for (i, w) in pack.words.iter().enumerate() {
            ensure!(!normalize(&w.word).is_empty(), "Entry {} has no word", i + 1);
        }
        Ok(pack)
    }
}

/// One replacement made in a transcript.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Correction {
    pub start: f64,
    pub heard: String,
    pub word: String,
    /// What made a `maybe` spelling count as the word.
    #[serde(skip_serializing_if = "String::is_empty")]
    pub clue: String,
}

/// How far from a `maybe` spelling its clues can be.
const CLUE_WORDS: usize = 4;
const CLUE_SECONDS: f64 = 3.0;
/// How close the word itself has to be said clearly to count as a clue.
const SAID_SECONDS: f64 = 4.0;

/// The selected packs, ready for matching. When packs disagree, the first one wins.
#[derive(Debug, Clone, Default)]
pub struct Vocabulary {
    /// Normalized spelling, one string per spoken word, to the correct spelling.
    exact: HashMap<Vec<String>, String>,
    sounds: HashMap<String, Vec<(String, String)>>,
    longest: usize,
    /// Spellings that need a clue, to indexes into `guesses`.
    maybe: HashMap<Vec<String>, Vec<usize>>,
    guesses: Vec<Guess>,
}

#[derive(Debug, Clone)]
struct Guess {
    word: String,
    key: Vec<String>,
    near: Vec<Clue>,
    not_near: Vec<Clue>,
}

impl Vocabulary {
    pub fn new<'a>(packs: impl IntoIterator<Item = &'a WordPack>) -> Self {
        let mut vocab = Self::default();
        let packs: Vec<&WordPack> = packs.into_iter().collect();
        let words: Vec<&PackWord> = packs.iter().flat_map(|p| &p.words).collect();
        // Correct spellings go first, so one word's misspelling can't take over another word.
        for w in &words {
            vocab.add_exact(&w.word, &w.word);
        }
        for w in &words {
            for heard in &w.heard_as {
                vocab.add_exact(heard, &w.word);
            }
            for sound in &w.sounds_like {
                let sound = phones(sound);
                // Very short sounds match far too much.
                if sound.len() >= 4 {
                    let group = vocab.sounds.entry(consonants(&sound)).or_default();
                    group.push((sound, w.word.trim().to_string()));
                }
            }
        }
        for pack in packs {
            for w in pack.words.iter().filter(|w| !w.maybe.is_empty()) {
                for spelling in w.maybe.iter().map(|m| key_of(m)) {
                    // A spelling that is always replaced, or right for another word, needs no guess.
                    if !spelling.is_empty() && !vocab.exact.contains_key(&spelling) {
                        vocab.longest = vocab.longest.max(spelling.len());
                        vocab.maybe.entry(spelling).or_default().push(vocab.guesses.len());
                    }
                }
                vocab.guesses.push(Guess {
                    word: w.word.trim().to_string(),
                    key: key_of(&w.word),
                    near: w.near.iter().chain(&pack.near).filter_map(|c| Clue::new(c)).collect(),
                    not_near: w.not_near.iter().chain(&pack.not_near).filter_map(|c| Clue::new(c)).collect(),
                });
            }
        }
        vocab
    }

    fn add_exact(&mut self, heard: &str, word: &str) {
        let key = key_of(heard);
        if !key.is_empty() {
            self.longest = self.longest.max(key.len());
            self.exact.entry(key).or_insert_with(|| word.trim().to_string());
        }
    }

    pub fn is_empty(&self) -> bool {
        self.exact.is_empty()
    }

    /// Fixes the words of each segment in place and returns what changed.
    pub fn correct(&self, segments: &mut [AsrSegment]) -> Vec<Correction> {
        if self.is_empty() {
            return Vec::new();
        }
        let mut made = Vec::new();
        let mut fixed: Vec<Vec<WordTiming>> = Vec::with_capacity(segments.len());
        for seg in segments.iter() {
            // Some engines return text without word times.
            let (words, sure) = self.correct_words(if seg.words.is_empty() {
                crate::engines::whisper::estimate_word_timings(&seg.text, seg.start, seg.end)
            } else {
                seg.words.clone()
            });
            fixed.push(words);
            made.push(sure);
        }
        // Clues can be in the segment before or after, and can be corrected words themselves.
        for (i, guessed) in self.guess(&mut fixed) {
            made[i].push(guessed);
        }
        for ((seg, words), made) in segments.iter_mut().zip(fixed).zip(&mut made) {
            made.sort_by(|a, b| a.start.total_cmp(&b.start));
            if !made.is_empty() {
                seg.text = words.iter().map(|w| w.text.trim()).collect::<Vec<_>>().join(" ");
            }
            if !seg.words.is_empty() {
                seg.words = words;
            }
        }
        made.into_iter().flatten().collect()
    }

    fn correct_words(&self, words: Vec<WordTiming>) -> (Vec<WordTiming>, Vec<Correction>) {
        let tokens: Vec<Token> = words.iter().map(|w| Token::new(&w.text)).collect();
        let (mut out, mut made) = (Vec::with_capacity(words.len()), Vec::new());
        let mut i = 0;
        while i < words.len() {
            let Some((len, word, ending)) = self.match_at(&tokens[i..]) else {
                out.push(words[i].clone());
                i += 1;
                continue;
            };
            let (fixed, correction) = replace(&words[i..i + len], &tokens[i..i + len], word, ending, "", starts_sentence(&tokens, i));
            out.push(fixed);
            made.extend(correction);
            i += len;
        }
        (out, made)
    }

    /// Replaces `maybe` spellings that have a clue. Returns the changes with their segment.
    fn guess(&self, segments: &mut [Vec<WordTiming>]) -> Vec<(usize, Correction)> {
        if self.maybe.is_empty() {
            return Vec::new();
        }
        let tokens: Vec<Vec<Token>> = segments.iter().map(|s| s.iter().map(|w| Token::new(&w.text)).collect()).collect();
        let mut said = Vec::new();
        let mut places = Vec::new();
        for (s, words) in segments.iter().enumerate() {
            for (i, w) in words.iter().enumerate() {
                if let Some(found) = self.maybe_at(&tokens[s][i..]) {
                    places.push(Place { segment: s, at: i, said: said.len(), found });
                }
                said.extend(key_of(&w.text).into_iter().map(|text| Said { text, start: w.start, end: w.end }));
            }
        }
        // Any reason to take a spelling literally counts for every word it could stand for.
        for place in &mut places {
            place.found.retain(|f| f.guesses.iter().all(|&g| clue(&self.guesses[g].not_near, &said, place.said, f.len).is_none()));
        }
        // Clues from other words come first. Then a name that is certain in one place
        // settles unclear ones right next to it: "fire, fire, fire half".
        let mut chosen: Vec<(&Place, &Found, &Guess, String)> = Vec::new();
        let mut open = Vec::new();
        for place in &places {
            let overlaps = chosen.last().is_some_and(|(p, f, ..)| p.segment == place.segment && p.at + f.len > place.at);
            if overlaps {
                continue;
            }
            let best = place.found.iter().find_map(|f| {
                f.guesses.iter().map(|&g| &self.guesses[g]).find_map(|g| {
                    clue(&g.near, &said, place.said, f.len).map(|c| (f, g, c.to_string()))
                })
            });
            match best {
                Some((f, g, c)) => chosen.push((place, f, g, c)),
                None => open.push(place),
            }
        }
        let certain: Vec<(&[String], f64, f64)> =
            chosen.iter().map(|(p, f, g, _)| (g.key.as_slice(), said[p.said].start, said[p.said + f.len - 1].end)).collect();
        let mut settled = Vec::new();
        for place in open {
            settled.extend(place.found.iter().find_map(|f| {
                let (start, end) = (said[place.said].start, said[place.said + f.len - 1].end);
                let close = |s: f64, e: f64| s - end < SAID_SECONDS && start - e < SAID_SECONDS;
                f.guesses.iter().map(|&g| &self.guesses[g]).find_map(|g| {
                    let clear = said_near(&g.key, &said, place.said, close) || certain.iter().any(|(k, s, e)| *k == g.key && close(*s, *e));
                    clear.then(|| (place, f, g, g.word.clone()))
                })
            }));
        }
        chosen.extend(settled);
        chosen.sort_by_key(|(p, ..)| (p.segment, p.at));
        chosen.dedup_by(|b, a| a.0.segment == b.0.segment && a.0.at + a.1.len > b.0.at);
        let mut made = Vec::new();
        // From the end, so earlier positions stay valid.
        for (p, f, g, clue) in chosen.into_iter().rev() {
            let range = p.at..p.at + f.len;
            let words = &mut segments[p.segment];
            let said = &tokens[p.segment];
            let (fixed, correction) = replace(&words[range.clone()], &said[range.clone()], &g.word, f.ending, &clue, starts_sentence(said, p.at));
            words.splice(range, [fixed]);
            made.extend(correction.map(|c| (p.segment, c)));
        }
        made
    }

    /// The `maybe` spellings starting at the first token, longest first.
    fn maybe_at(&self, tokens: &[Token]) -> Option<Vec<Found>> {
        let found: Vec<Found> = (1..=self.reach(tokens))
            .rev()
            .flat_map(|len| keys(&tokens[..len]).into_iter().map(move |(key, ending)| (len, key, ending)))
            .filter_map(|(len, key, ending)| Some(Found { len, ending, guesses: self.maybe.get(&key)?.clone() }))
            .collect();
        (!found.is_empty()).then_some(found)
    }

    /// How many tokens one name can span: it doesn't continue past a comma or the
    /// end of a sentence.
    fn reach(&self, tokens: &[Token]) -> usize {
        let mut reach = 0;
        for t in tokens.iter().take(self.longest.max(2)) {
            if t.norm.is_empty() || (reach > 0 && !t.before.is_empty()) {
                break;
            }
            reach += 1;
            if !t.after.is_empty() && !t.is_initial() {
                break;
            }
        }
        reach
    }

    /// The longest match starting at the first token: its length, the correct
    /// spelling and an ending (`'s`) to keep.
    fn match_at(&self, tokens: &[Token]) -> Option<(usize, &str, &'static str)> {
        let reach = self.reach(tokens);
        for len in (1..=reach).rev() {
            for (key, ending) in keys(&tokens[..len]) {
                if let Some(word) = self.exact.get(&key) {
                    return Some((len, word, ending));
                }
            }
        }
        // A pronunciation can also be split in two: "suz oo".
        for len in (1..=reach.min(2)).rev() {
            if tokens[..len].iter().any(|t| t.is_common()) {
                continue;
            }
            let last = &tokens[len - 1];
            for (tail, ending) in [(Some(&last.norm), ""), (last.possessive.as_ref(), "'s")] {
                let Some(tail) = tail else { continue };
                let mut spoken: String = tokens[..len - 1].iter().map(|t| t.norm.as_str()).collect();
                spoken.push_str(tail);
                if let Some(word) = self.sounding_like(&spoken) {
                    return Some((len, word, ending));
                }
            }
        }
        None
    }

    fn sounding_like(&self, spoken: &str) -> Option<&str> {
        let sound = phones(spoken);
        self.sounds
            .get(&consonants(&sound))?
            .iter()
            .map(|(known, word)| (vowel_differences(&sound, known), word))
            .filter(|(differences, _)| *differences <= 1)
            .min_by_key(|(differences, _)| *differences)
            .map(|(_, word)| word.as_str())
    }
}

/// A `maybe` spelling in the transcript, by the position of its first word.
struct Place {
    segment: usize,
    at: usize,
    /// The same position in the list of all words.
    said: usize,
    found: Vec<Found>,
}

struct Found {
    len: usize,
    ending: &'static str,
    guesses: Vec<usize>,
}

/// One word of the whole transcript, with the certain corrections already made.
struct Said {
    text: String,
    start: f64,
    end: f64,
}

/// Something said around a `maybe` spelling.
#[derive(Debug, Clone)]
struct Clue {
    written: String,
    before: Vec<String>,
    after: Vec<String>,
    /// Written with `_`: the words have to be right before and after the spelling.
    placed: bool,
}

impl Clue {
    fn new(written: &str) -> Option<Self> {
        let (before, after) = written.split_once('_').unwrap_or((written, ""));
        let clue = Self { written: written.trim().into(), before: key_of(before), after: key_of(after), placed: written.contains('_') };
        (!clue.before.is_empty() || !clue.after.is_empty()).then_some(clue)
    }

    fn fits(&self, before: &[Said], after: &[Said]) -> bool {
        let same = |said: &[Said], clue: &[String]| said.iter().map(|s| &s.text).eq(clue);
        if self.placed {
            return before.len() >= self.before.len()
                && after.len() >= self.after.len()
                && same(&before[before.len() - self.before.len()..], &self.before)
                && same(&after[..self.after.len()], &self.after);
        }
        [before, after].iter().any(|side| side.windows(self.before.len()).any(|w| same(w, &self.before)))
    }
}

/// The first clue around the `len` words at `at`.
fn clue<'a>(clues: &'a [Clue], said: &[Said], at: usize, len: usize) -> Option<&'a str> {
    let (start, end) = (said[at].start, said[at + len - 1].end);
    let mut from = at;
    while from > 0 && at - from < CLUE_WORDS && start - said[from - 1].end < CLUE_SECONDS {
        from -= 1;
    }
    let mut to = at + len;
    while to < said.len() && to - at - len < CLUE_WORDS && said[to].start - end < CLUE_SECONDS {
        to += 1;
    }
    let (before, after) = (&said[from..at], &said[at + len..to]);
    clues.iter().find(|c| c.fits(before, after)).map(|c| c.written.as_str())
}

/// Whether `key` was said within the time that `close` allows around word `at`.
fn said_near(key: &[String], said: &[Said], at: usize, close: impl Fn(f64, f64) -> bool) -> bool {
    let from = (0..at).rev().take_while(|&i| close(said[i].start, said[i].end)).last().unwrap_or(at);
    let to = (at..said.len()).take_while(|&i| close(said[i].start, said[i].end)).last().map_or(at, |i| i + 1);
    said[from..to].windows(key.len()).any(|w| w.iter().map(|s| &s.text).eq(key))
}

fn starts_sentence(tokens: &[Token], at: usize) -> bool {
    at == 0 || tokens[at - 1].after.contains(['.', '!', '?'])
}

/// Puts `word` in place of the heard words, keeping the punctuation around them.
fn replace(words: &[WordTiming], tokens: &[Token], word: &str, ending: &str, clue: &str, starts: bool) -> (WordTiming, Option<Correction>) {
    let (first, last) = (&words[0], &words[words.len() - 1]);
    let (before, after) = (&tokens[0].before, &tokens[tokens.len() - 1].after);
    // "On van" becomes "On Ven", not "on Ven".
    let word = match word.split_once(' ') {
        Some((start, rest)) if start.starts_with(char::is_lowercase) && normalize(start) == tokens[0].norm => {
            format!("{} {rest}", first.text.trim().trim_start_matches(before.as_str()))
        }
        // "on van" can become "On Ven" too, but a name such as "mp3" keeps its spelling.
        Some((start, _)) if starts && first.text.trim_start_matches(before.as_str()).starts_with(char::is_uppercase) && start.chars().all(char::is_lowercase) => {
            let mut letters = word.chars();
            letters.next().into_iter().flat_map(char::to_uppercase).chain(letters).collect()
        }
        _ => word.to_string(),
    };
    // "B.O.B." at the end of a sentence needs no second period.
    let after = if ending.is_empty() && word.ends_with('.') { after.strip_prefix('.').unwrap_or(after) } else { after };
    let text = format!("{before}{word}{ending}{after}");
    let heard = words.iter().map(|w| w.text.trim()).collect::<Vec<_>>().join(" ");
    let made = (text != heard).then(|| Correction { start: first.start, heard, word, clue: clue.into() });
    (WordTiming { start: first.start, end: last.end, text, probability: first.probability }, made)
}

/// The comparable spelling of each word in `text`.
fn key_of(text: &str) -> Vec<String> {
    text.split_whitespace().map(normalize).filter(|t| !t.is_empty()).collect()
}

/// What to look up for these tokens, with the ending to keep: "Farah's" is looked up
/// as it is and as "Farah" with `'s`.
fn keys(tokens: &[Token]) -> Vec<(Vec<String>, &'static str)> {
    let key = spelling(tokens);
    let last = &tokens[tokens.len() - 1];
    let owner = last.possessive.as_ref().map(|stem| {
        let mut key = key.clone();
        if let Some(end) = key.last_mut() {
            end.replace_range(end.len() - last.norm.len().., stem);
        }
        (key, "'s")
    });
    std::iter::once((key, "")).chain(owner).collect()
}

/// A transcript word split into punctuation and a comparable spelling.
struct Token {
    before: String,
    after: String,
    norm: String,
    /// The comparable spelling without `'s`, when the word ends in it.
    possessive: Option<String>,
}

impl Token {
    fn new(text: &str) -> Self {
        let text = text.trim();
        let core = text.trim_matches(|c: char| !c.is_alphanumeric());
        let at = text.find(core).unwrap_or(0);
        let stem = core.strip_suffix("'s").or_else(|| core.strip_suffix("\u{2019}s"));
        Self {
            before: text[..at].to_string(),
            after: text[at + core.len()..].to_string(),
            norm: normalize(core),
            possessive: stem.map(normalize).filter(|s| !s.is_empty()),
        }
    }

    fn is_initial(&self) -> bool {
        self.after == "." && self.norm.chars().count() == 1
    }

    fn is_common(&self) -> bool {
        static WORDS: OnceLock<HashSet<String>> = OnceLock::new();
        let words = WORDS.get_or_init(|| include_str!("common_words.txt").split_whitespace().map(normalize).collect());
        words.contains(&self.norm) || self.possessive.as_ref().is_some_and(|s| words.contains(s))
    }
}

/// The words to look up. Initials join the next word, so "D. Va" reads as "dva".
fn spelling(tokens: &[Token]) -> Vec<String> {
    let mut key: Vec<String> = Vec::with_capacity(tokens.len());
    let mut joins = false;
    for t in tokens {
        match key.last_mut() {
            Some(initials) if joins => initials.push_str(&t.norm),
            _ => key.push(t.norm.clone()),
        }
        joins = t.is_initial();
    }
    key
}

/// Lowercase letters and digits only, without accents: `D.Va` and `dva` are equal.
fn normalize(text: &str) -> String {
    text.chars().flat_map(char::to_lowercase).filter(|c| c.is_alphanumeric()).map(plain_letter).collect()
}

fn plain_letter(c: char) -> char {
    match c {
        'à'..='å' | 'ā' | 'ă' | 'ą' => 'a',
        'ç' | 'ć' | 'č' => 'c',
        'è'..='ë' | 'ē' | 'ę' | 'ě' => 'e',
        'ì'..='ï' | 'ī' => 'i',
        'ñ' | 'ń' | 'ň' => 'n',
        'ò'..='ö' | 'ø' | 'ō' | 'ő' => 'o',
        'ś' | 'š' | 'ş' => 's',
        'ù'..='ü' | 'ū' | 'ů' | 'ű' => 'u',
        'ý' | 'ÿ' => 'y',
        'ź' | 'ż' | 'ž' => 'z',
        c => c,
    }
}

/// A rough sound of an English-style spelling: one letter per consonant sound and
/// `a`, `i` or `u` per vowel sound. `Farah`, `Pharah` and `fair-uh` come out alike.
fn phones(text: &str) -> String {
    let s: Vec<char> = normalize(text).chars().collect();
    let at = |i: usize| s.get(i).copied().unwrap_or(' ');
    let mut out = String::new();
    let mut i = 0;
    while i < s.len() {
        let c = s[i];
        if is_vowel(c) || c == 'y' && (i > 0 && !is_vowel(at(i + 1))) {
            // A run of vowels is one sound, named after its first letter.
            let sound = match c {
                'a' => 'a',
                'e' | 'i' | 'y' => 'i',
                _ => 'u',
            };
            let start = i;
            while i < s.len() && (is_vowel(s[i]) || s[i] == 'y') {
                i += 1;
            }
            // Silent: a final `e` after a consonant, as in "tune".
            if !(c == 'e' && start > 1 && i == s.len() && i - start == 1) {
                out.push(sound);
            }
            continue;
        }
        let (sound, used) = match (c, at(i + 1)) {
            ('p', 'h') => ("f", 2),
            ('s', 'h') => ("S", 2),
            ('c', 'h') | ('t', 'c') => ("C", if c == 't' && at(i + 2) == 'h' { 3 } else { 2 }),
            ('t', 'h') => ("t", 2),
            ('c', 'k') => ("k", 2),
            ('g', 'h') if i > 0 => ("", 2),
            ('k', 'n') if i == 0 => ("n", 2),
            ('w', 'r') if i == 0 => ("r", 2),
            ('q', 'u') => ("kw", 2),
            ('c', 'e' | 'i' | 'y') => ("s", 1),
            ('c' | 'q', _) => ("k", 1),
            ('x', _) => ("ks", 1),
            ('z', _) => ("s", 1),
            // Silent after a vowel: "Farah", "low".
            ('h' | 'w', n) if i > 0 && !is_vowel(n) => ("", 1),
            _ => ("", 0),
        };
        if used == 0 {
            if !out.ends_with(c) {
                out.push(c);
            }
            i += 1;
        } else {
            if sound.is_empty() || !out.ends_with(sound) {
                out.push_str(sound);
            }
            i += used;
        }
    }
    out
}

fn is_vowel(c: char) -> bool {
    matches!(c, 'a' | 'e' | 'i' | 'o' | 'u')
}

/// The consonants, with `-` holding the place of each vowel sound.
fn consonants(sound: &str) -> String {
    sound.chars().map(|c| if is_vowel(c) { '-' } else { c }).collect()
}

/// How many vowel sounds differ between two sounds with the same consonants.
fn vowel_differences(a: &str, b: &str) -> usize {
    a.chars().zip(b.chars()).filter(|(a, b)| a != b).count()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pack(json: &str) -> WordPack {
        WordPack::from_json(json).unwrap()
    }

    fn sample() -> WordPack {
        pack(r#"{"name": "Test", "words": [
            {"word": "Pharah", "sounds_like": "fair-uh", "heard_as": ["Farron"], "context": "Flying hero"},
            {"word": "D.Va", "sounds_like": ["dee-vuh"], "heard_as": ["Deba"]},
            {"word": "Torbjörn", "heard_as": ["tor beyond", "Torge"]},
            {"word": "ffmpeg"},
            {"word": "Jetpack Cat"}
        ]}"#)
    }

    fn fix(vocab: &Vocabulary, text: &str) -> String {
        let words = crate::engines::whisper::estimate_word_timings(text, 0.0, 5.0);
        let mut segs = [AsrSegment { start: 0.0, end: 5.0, text: text.into(), words }];
        let made = vocab.correct(&mut segs);
        let joined: Vec<_> = segs[0].words.iter().map(|w| w.text.clone()).collect();
        assert_eq!(segs[0].text, joined.join(" "));
        assert_eq!(made.is_empty(), segs[0].text == text);
        segs[0].text.clone()
    }

    #[test]
    fn names_are_fixed_by_sound_and_by_listed_spelling() {
        let v = Vocabulary::new([&sample()]);
        for (heard, right) in [
            ("I shoot Farah, right?", "I shoot Pharah, right?"),
            ("Fara and Farrah and Pharaoh", "Pharah and Pharah and Pharah"),
            ("Farron's rockets", "Pharah's rockets"),
            ("look diva. Deva's bomb", "look D.Va. D.Va's bomb"),
            ("(D. Va) d.va and D. Va's", "(D.Va) D.Va and D.Va's"),
            ("get tor beyond now", "get Torbjörn now"),
            ("Ffmpeg plays jetpack cat", "ffmpeg plays Jetpack Cat"),
        ] {
            assert_eq!(fix(&v, heard), right);
        }
    }

    #[test]
    fn everyday_words_and_split_sentences_stay() {
        let v = Vocabulary::new([&sample()]);
        for text in ["a fairy on the ferry was very fair", "go far, uh, further", "dive a bit", "the tor. Beyond that", "nice jetpack, cat", "... - 7"] {
            assert_eq!(fix(&v, text), text);
        }
    }

    #[test]
    fn merged_words_keep_their_times() {
        let v = Vocabulary::new([&sample()]);
        let word = |start: f64, text: &str| WordTiming { start, end: start + 0.5, text: text.into(), probability: None };
        let (words, made) = v.correct_words(vec![word(1.0, "tor"), word(2.0, "beyond!"), word(3.0, "yes")]);
        assert_eq!(words.len(), 2);
        assert_eq!((words[0].start, words[0].end, words[0].text.as_str()), (1.0, 2.5, "Torbjörn!"));
        assert_eq!(made, [Correction { start: 1.0, heard: "tor beyond!".into(), word: "Torbjörn".into(), clue: String::new() }]);
    }

    #[test]
    fn packs_combine_and_the_first_wins() {
        let friends = pack(r#"{"name": "Friends", "words": [{"word": "Mayari", "heard_as": ["Mayar", "Torge"]}, {"word": "Deba"}]}"#);
        let v = Vocabulary::new([&sample(), &friends]);
        assert_eq!(fix(&v, "Mayar and Farah and Torge"), "Mayari and Pharah and Torbjörn");
        // Another word's correct spelling is never treated as a mistake.
        assert_eq!(fix(&v, "hi Deba"), "hi Deba");
    }

    #[test]
    fn a_phrase_keeps_a_capital_at_the_start_of_a_sentence() {
        let v = Vocabulary::new([&pack(r#"{"name": "P", "words": [{"word": "on Ven", "heard_as": ["on van"]}, {"word": "Ven dead", "heard_as": ["Van dad"]}]}"#)]);
        assert_eq!(fix(&v, "On van, on van. (On van) van dad ven dead"), "On Ven, on Ven. (On Ven) Ven dead Ven dead");
        let v = Vocabulary::new([&pack(r#"{"name": "P", "words": [
            {"word": "they have", "heard_as": ["Day halve"], "maybe": ["dave"], "near": ["_ cat"]},
            {"word": "mp3 files", "heard_as": ["Empty free files"]},
            {"word": "B.O.B.", "heard_as": ["Bob"]}
        ]}"#)]);
        assert_eq!(fix(&v, "Day halve it. Dave cat? (Day halve) so Day halve"), "They have it. They have cat? (They have) so they have");
        assert_eq!(fix(&v, "Empty free files Bob. Bob, Bob's Bob?"), "mp3 files B.O.B. B.O.B., B.O.B.'s B.O.B.?");
    }

    fn callouts() -> Vocabulary {
        Vocabulary::new([&pack(r#"{"name": "Callouts", "near": ["_ half"], "words": [
            {"word": "Pharah", "heard_as": "Farah", "maybe": ["fire", "far", "the fire"], "near": ["shooting _", "barrage"], "not_near": ["how _", "three two"]},
            {"word": "Freja", "maybe": ["fire", "Farah"], "near": ["bola shot"]}
        ]}"#)])
    }

    #[test]
    fn unclear_words_change_only_next_to_a_clue() {
        let v = callouts();
        for (heard, right) in [
            // Right before or after, also past a comma.
            ("I'm shooting fire.", "I'm shooting Pharah."),
            ("Fire, half!", "Pharah, half!"),
            // Anywhere close, and with the pack's own clues.
            ("careful, barrage from the far", "careful, barrage from the Pharah"),
            ("a bola shot, fire", "a bola shot, Freja"),
            // The name itself was clear a moment ago, or is settled by a clue.
            ("Farah is up. Fire fire's fire", "Pharah is up. Pharah Pharah's Pharah"),
            ("fire, fire, fire half", "Pharah, Pharah, Pharah half"),
        ] {
            assert_eq!(fix(&v, heard), right);
        }
        for text in [
            "open fire",
            "shooting at the fire",
            "barrage is a long way off, not far",
            "how far half of it is",
            "three, two, fire half",
            "Pharah was on the other side, so how far was it",
        ] {
            assert_eq!(fix(&v, text), text);
        }
    }

    #[test]
    fn clues_count_across_segments_but_not_after_a_pause() {
        let v = callouts();
        let said = |start: f64, text: &str| AsrSegment {
            start,
            end: start + 1.0,
            text: text.into(),
            words: vec![WordTiming { start, end: start + 1.0, text: text.into(), probability: None }],
        };
        let mut segs = [said(0.0, "Varash"), said(1.5, "shooting"), said(2.5, "fire."), said(9.0, "shooting"), said(13.0, "fire.")];
        let made = v.correct(&mut segs);
        assert_eq!((segs[2].text.as_str(), segs[2].words[0].text.as_str(), segs[4].text.as_str()), ("Pharah.", "Pharah.", "fire."));
        assert_eq!(made, [Correction { start: 2.5, heard: "fire.".into(), word: "Pharah".into(), clue: "shooting _".into() }]);
    }

    #[test]
    fn text_without_word_times_is_fixed_too() {
        let mut segs = [AsrSegment { start: 0.0, end: 1.0, text: "hi Farah".into(), words: vec![] }];
        Vocabulary::new([&sample()]).correct(&mut segs);
        assert_eq!(segs[0].text, "hi Pharah");
        assert!(segs[0].words.is_empty());
    }

    /// Prints what `VERBATIM_TEST_PACK` (several paths separated by `;`) changes in a
    /// saved `*.words.json`, with the words around each change.
    #[test]
    #[ignore = "requires VERBATIM_TEST_PACK and VERBATIM_TEST_WORDS"]
    fn replay_a_saved_transcript() {
        let read = |name: &str| std::fs::read_to_string(std::env::var(name).unwrap()).unwrap();
        let words: Vec<WordTiming> = serde_json::from_str(&read("VERBATIM_TEST_WORDS")).unwrap();
        let total = words.len();
        let started = std::time::Instant::now();
        let packs: Vec<WordPack> =
            std::env::var("VERBATIM_TEST_PACK").unwrap().split(';').map(|p| pack(&std::fs::read_to_string(p).unwrap())).collect();
        let vocab = Vocabulary::new(&packs);
        let (_, made) = vocab.correct_words(words.clone());
        let elapsed = started.elapsed();
        let mut counts = std::collections::BTreeMap::new();
        for c in &made {
            let at = words.partition_point(|w| w.start < c.start);
            let around: Vec<_> = words[at.saturating_sub(4)..(at + 6).min(total)].iter().map(|w| w.text.as_str()).collect();
            let key = (c.word.as_str(), c.heard.trim_matches(|c: char| !c.is_alphanumeric()));
            counts.entry(key).or_insert_with(Vec::new).push(around.join(" "));
        }
        for ((word, heard), seen) in counts {
            println!("{word} <- {heard} ({}) | {}", seen.len(), seen[..seen.len().min(3)].join(" | "));
        }
        println!("{} of {total} words in {:?}", made.len(), elapsed);
    }

    #[test]
    fn unusable_packs_are_refused() {
        for bad in ["", "[]", r#"{"name":"","words":[{"word":"a"}]}"#, r#"{"name":"x","words":[]}"#, r#"{"name":"x","words":[{"word":" . "}]}"#] {
            assert!(WordPack::from_json(bad).is_err(), "{bad}");
        }
        assert!(WordPack::from_json("\u{feff}{\"name\":\"x\",\"words\":[{\"word\":\"a\"}]}").is_ok());
    }
}
