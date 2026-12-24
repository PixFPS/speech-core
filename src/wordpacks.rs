//! Word packs: names and terms a recognizer tends to misspell, with how each one
//! sounds and what it is. Any number of packs can be combined for one transcription.
//!
//! Packs work on the recognized words, so they behave the same with every engine,
//! including those that take no prompt. A word is replaced when it was heard as
//! one of the listed spellings, or when it sounds like the listed pronunciation
//! and isn't an everyday English word. Spellings that are often right as they are
//! can be listed as `maybe`: they are only replaced when the words around them fit.
use crate::types::{after_space, is_spaceless, join_words, push_word, split_words, WordTiming};
use crate::engines::AsrSegment;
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
/// Words further apart than this are not one name.
const NAME_PAUSE: f64 = 2.0;
/// The most initials read as one name, such as `N. A. S. A.`
const MAX_INITIALS: usize = 10;
/// Longer spellings are left out. Matching gets slow with the square of their length.
const MAX_SPELLING: usize = 64;

/// The selected packs, ready for matching. When packs disagree, the first one wins.
#[derive(Debug, Clone, Default)]
pub struct Vocabulary {
    /// Normalized spelling, one string per spoken word, to the correct spelling.
    exact: HashMap<Vec<String>, String>,
    sounds: HashMap<String, Vec<(String, String)>>,
    longest: usize,
    /// The first word of every spelling, to the length of the longest one that starts with it.
    starts: HashMap<String, usize>,
    /// Spellings that need a clue, to indexes into `guesses`.
    maybe: HashMap<Vec<String>, Vec<usize>>,
    guesses: Vec<Guess>,
    /// The guesses for each name, by its first word.
    named: HashMap<String, Vec<usize>>,
    clues: Clues,
}

#[derive(Debug, Clone)]
struct Guess {
    word: String,
    key: Vec<String>,
    /// Indexes into the clues.
    near: Vec<usize>,
    not_near: Vec<usize>,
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
                // The sound rules are for Latin letters.
                if sound.contains(is_spaceless) {
                    vocab.add_exact(sound, &w.word);
                    continue;
                }
                let sound = phones(sound);
                // Very short sounds match far too much.
                if sound.len() >= 4 {
                    let group = vocab.sounds.entry(consonants(&sound)).or_default();
                    if group.iter().all(|(known, _)| *known != sound) {
                        group.push((sound, w.word.trim().to_string()));
                    }
                }
            }
        }
        let mut spaced = Vec::new();
        for pack in packs {
            let near = vocab.clues.add(&pack.near);
            let not_near = vocab.clues.add(&pack.not_near);
            for w in pack.words.iter().filter(|w| !w.maybe.is_empty()) {
                let at = vocab.guesses.len();
                for spelling in &w.maybe {
                    vocab.add_maybe(key_of(spelling), at);
                    spaced.extend(spaced_key(spelling).map(|key| (key, at)));
                }
                let key = key_of(&w.word);
                vocab.named.entry(key[0].clone()).or_default().push(at);
                vocab.guesses.push(Guess {
                    word: w.word.trim().to_string(),
                    key,
                    near: vocab.clues.add(&w.near).into_iter().chain(near.iter().copied()).collect(),
                    not_near: vocab.clues.add(&w.not_near).into_iter().chain(not_near.iter().copied()).collect(),
                });
            }
        }
        // "tor-beyond" is also heard as "tor beyond", unless a pack says otherwise.
        for w in &words {
            for key in std::iter::once(&w.word).chain(&w.heard_as).filter_map(|s| spaced_key(s)) {
                if !vocab.maybe.contains_key(&key) && vocab.fits(&key) {
                    vocab.exact.entry(key).or_insert_with(|| w.word.trim().to_string());
                }
            }
        }
        for (key, at) in spaced {
            vocab.add_maybe(key, at);
        }
        vocab
    }

    fn add_exact(&mut self, heard: &str, word: &str) {
        let key = key_of(heard);
        if self.fits(&key) {
            self.exact.entry(key).or_insert_with(|| word.trim().to_string());
        }
    }

    /// Whether the spelling can be used. If so, its length is noted.
    fn fits(&mut self, key: &[String]) -> bool {
        let Some(first) = key.first().filter(|_| key.len() <= MAX_SPELLING) else { return false };
        self.longest = self.longest.max(key.len());
        let longest = self.starts.entry(first.clone()).or_default();
        *longest = key.len().max(*longest);
        true
    }

    fn add_maybe(&mut self, key: Vec<String>, guess: usize) {
        // A spelling that is always replaced, or right for another word, needs no guess.
        if self.exact.contains_key(&key) || !self.fits(&key) {
            return;
        }
        let guesses = self.maybe.entry(key).or_default();
        if guesses.last() != Some(&guess) {
            guesses.push(guess);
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
                single_words(&crate::engines::whisper::estimate_word_timings(&seg.text, seg.start, seg.end))
            } else {
                single_words(&seg.words)
            });
            fixed.push(words);
            made.push(sure);
        }
        // Clues can be in the segment before or after, and can be corrected words themselves.
        for (i, guessed) in self.guess(&mut fixed) {
            made[i].push(guessed);
        }
        for ((seg, words), made) in segments.iter_mut().zip(fixed).zip(&mut made) {
            if made.is_empty() {
                continue;
            }
            made.sort_by(|a, b| a.start.total_cmp(&b.start));
            let words = without_extra_spaces(words);
            seg.text = join_words(&words);
            if !seg.words.is_empty() {
                seg.words = words;
            }
        }
        made.into_iter().flatten().collect()
    }

    fn correct_words(&self, words: Vec<WordTiming>) -> (Vec<WordTiming>, Vec<Correction>) {
        let tokens: Vec<Token> = words.iter().map(Token::new).collect();
        let (mut out, mut made) = (Vec::with_capacity(words.len()), Vec::new());
        let mut i = 0;
        while i < words.len() {
            let Some((len, word, ending)) = self.match_at(&tokens, i) else {
                out.push(words[i].clone());
                i += 1;
                continue;
            };
            let (fixed, correction) = replace(&words, &tokens, i..i + len, word, ending, "");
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
        let tokens: Vec<Vec<Token>> = segments.iter().map(|s| s.iter().map(Token::new).collect()).collect();
        let mut said = Vec::new();
        let mut places = Vec::new();
        for (s, words) in segments.iter().enumerate() {
            for (i, w) in words.iter().enumerate() {
                if let Some(found) = self.maybe_at(&tokens[s], i) {
                    places.push(Place { segment: s, at: i, said: said.len(), found });
                }
                said.extend(w.text.split_whitespace().filter_map(|text| Said::new(text, w)));
            }
        }
        for place in &mut places {
            for f in &mut place.found {
                f.clues = self.clues.around(&said, place.said, f.len);
            }
            // Any reason to take a spelling literally counts for every word it could stand for.
            place.found.retain(|f| f.clues.is_empty() || f.guesses.iter().all(|&g| f.clue(&self.guesses[g].not_near).is_none()));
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
            let best = place.found.iter().filter(|f| !f.clues.is_empty()).find_map(|f| {
                f.guesses.iter().map(|&g| &self.guesses[g]).find_map(|g| {
                    f.clue(&g.near).map(|c| (f, g, self.clues.all[c].written.clone()))
                })
            });
            match best {
                Some((f, g, c)) => chosen.push((place, f, g, c)),
                None => open.push(place),
            }
        }
        let certain: Vec<(usize, &[String], f64, f64)> =
            chosen.iter().map(|(p, f, g, _)| (p.said, g.key.as_slice(), said[p.said].start, said[p.said + f.len - 1].end)).collect();
        let mut settled = Vec::new();
        for place in open {
            settled.extend(place.found.iter().find_map(|f| {
                let (start, end) = (said[place.said].start, said[place.said + f.len - 1].end);
                let close = |s: f64, e: f64| s - end < SAID_SECONDS && start - e < SAID_SECONDS;
                let near = nearby(said.len(), place.said, |i| close(said[i].start, said[i].end));
                let next = certain.partition_point(|c| c.0 < place.said);
                let near_certain = nearby(certain.len(), next, |i| close(certain[i].2, certain[i].3));
                let heard = near.clone().map(|i| &said[i..near.end]).flat_map(|rest| {
                    self.named_by(rest).filter(move |&g| says(rest, &self.guesses[g].key).is_some())
                });
                let settled = certain[near_certain].iter().flat_map(|(_, key, ..)| {
                    self.named[&key[0]].iter().copied().filter(move |&g| self.guesses[g].key == *key)
                });
                let g = heard.chain(settled).filter(|&g| f.has(g)).min()?;
                Some((place, f, &self.guesses[g], self.guesses[g].word.clone()))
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
            let (fixed, correction) = replace(words, &tokens[p.segment], range.clone(), &g.word, f.ending, &clue);
            words.splice(range, [fixed]);
            made.extend(correction.map(|c| (p.segment, c)));
        }
        made
    }

    /// The `maybe` spellings starting at the first token, longest first.
    fn maybe_at(&self, tokens: &[Token], at: usize) -> Option<Vec<Found<'_>>> {
        let found: Vec<Found> = (1..=self.reach(&tokens[at..]))
            .rev()
            .filter(|&len| stands_alone(tokens, at, len))
            .flat_map(|len| keys(&tokens[at..at + len]).into_iter().map(move |(key, ending)| (len, key, ending)))
            .filter_map(|(len, key, ending)| Some(Found { len, ending, guesses: self.maybe.get(&key)?, clues: Vec::new() }))
            .collect();
        (!found.is_empty()).then_some(found)
    }

    /// The guesses for names that start with the first of these words.
    fn named_by<'a>(&'a self, said: &'a [Said]) -> impl Iterator<Item = usize> + 'a {
        let first = [Some(&said[0].text), said[0].parts.first()];
        first.into_iter().flatten().filter_map(|w| self.named.get(w)).flatten().copied()
    }

    /// How many tokens one name can span: it doesn't continue past a comma, a pause or
    /// the end of a sentence. Initials count as one word.
    fn reach(&self, tokens: &[Token]) -> usize {
        let (mut reach, mut words, mut initials) = (0usize, 0, 0);
        // Joined initials can start in more ways than one word.
        let longest = match tokens.first() {
            Some(t) if !t.is_initial() => {
                let firsts = [Some(&t.norm), t.possessive.as_ref(), t.parts.first()];
                firsts.into_iter().flatten().filter_map(|w| self.starts.get(w)).max().copied().unwrap_or(0)
            }
            _ => self.longest,
        };
        for t in tokens {
            let before = reach.checked_sub(1).map(|i| &tokens[i]);
            if t.norm.is_empty() || before.is_some_and(|b| !t.before.is_empty() || t.start - b.end > NAME_PAUSE) {
                break;
            }
            if before.is_some_and(Token::is_initial) && initials < MAX_INITIALS {
                initials += 1;
            } else {
                (words, initials) = (words + 1, 0);
            }
            if words > longest.max(2) || reach >= MAX_SPELLING * 2 {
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
    fn match_at(&self, tokens: &[Token], at: usize) -> Option<(usize, &str, &'static str)> {
        let reach = self.reach(&tokens[at..]);
        let alone = |len: &usize| stands_alone(tokens, at, *len);
        let tokens = &tokens[at..];
        for len in (1..=reach).rev().filter(alone) {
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
struct Place<'a> {
    segment: usize,
    at: usize,
    /// The same position in the list of all words.
    said: usize,
    found: Vec<Found<'a>>,
}

struct Found<'a> {
    len: usize,
    ending: &'static str,
    /// In ascending order.
    guesses: &'a [usize],
    /// The clues around it.
    clues: Vec<usize>,
}

impl Found<'_> {
    /// The first of `clues` that is around it.
    fn clue(&self, clues: &[usize]) -> Option<usize> {
        clues.iter().copied().find(|c| self.clues.contains(c))
    }

    fn has(&self, guess: usize) -> bool {
        self.guesses.binary_search(&guess).is_ok()
    }
}

/// One word of the whole transcript, with the certain corrections already made.
struct Said {
    text: String,
    /// The words of a hyphenated word.
    parts: Vec<String>,
    start: f64,
    end: f64,
}

impl Said {
    fn new(text: &str, w: &WordTiming) -> Option<Self> {
        let norm = normalize(text);
        (!norm.is_empty()).then(|| Self { text: norm, parts: hyphen_parts(text), start: w.start, end: w.end })
    }
}

/// How many of the first words in `said` say exactly `key`.
fn says(said: &[Said], key: &[String]) -> Option<usize> {
    let mut rest = key;
    for (i, s) in said.iter().enumerate() {
        if rest.is_empty() {
            return Some(i);
        }
        rest = match rest.strip_prefix(std::slice::from_ref(&s.text)) {
            Some(rest) => rest,
            None if s.parts.is_empty() => return None,
            None => rest.strip_prefix(s.parts.as_slice())?,
        };
    }
    rest.is_empty().then_some(said.len())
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
    /// The clue, and for hyphenated words also the same words with spaces.
    fn new(written: &str) -> Vec<Self> {
        let (before, after) = written.split_once('_').unwrap_or((written, ""));
        let clue = |before, after| Self { written: written.trim().into(), before, after, placed: written.contains('_') };
        let mut clues = vec![clue(key_of(before), key_of(after))];
        let spaced = |s: &str| key_of(&s.replace(is_hyphen, " "));
        if spaced(before) != clues[0].before || spaced(after) != clues[0].after {
            clues.push(clue(spaced(before), spaced(after)));
        }
        clues.retain(|c| !c.before.is_empty() || !c.after.is_empty());
        clues
    }

    fn fits(&self, before: &[Said], after: &[Said]) -> bool {
        if self.placed {
            let most = self.before.len().min(before.len());
            return (0..=most).any(|n| says(&before[before.len() - n..], &self.before) == Some(n))
                && says(after, &self.after).is_some();
        }
        [before, after].iter().any(|side| (0..side.len()).any(|i| says(&side[i..], &self.before).is_some()))
    }
}

/// Every clue in the selected packs once.
#[derive(Debug, Clone, Default)]
struct Clues {
    all: Vec<Clue>,
    known: HashMap<String, Vec<usize>>,
    /// The clues by their first word.
    first: HashMap<String, Vec<usize>>,
}

impl Clues {
    fn add(&mut self, written: &[String]) -> Vec<usize> {
        let mut ids = Vec::new();
        for text in written {
            if !self.known.contains_key(text) {
                let mut new = Vec::new();
                for clue in Clue::new(text) {
                    let first = clue.before.first().or(clue.after.first()).cloned().unwrap_or_default();
                    self.first.entry(first).or_default().push(self.all.len());
                    new.push(self.all.len());
                    self.all.push(clue);
                }
                self.known.insert(text.clone(), new);
            }
            ids.extend(&self.known[text]);
        }
        ids
    }

    /// The clues around the `len` words at `at`.
    fn around(&self, said: &[Said], at: usize, len: usize) -> Vec<usize> {
        let (start, end) = (said[at].start, said[at + len - 1].end);
        // A letter of a script without spaces counts as half a word.
        let half_words = |s: &Said| if s.text.starts_with(is_spaceless) { 1 } else { 2 };
        let (mut from, mut room) = (at, CLUE_WORDS * 2);
        while from > 0 && room >= half_words(&said[from - 1]) && start - said[from - 1].end < CLUE_SECONDS {
            from -= 1;
            room -= half_words(&said[from]);
        }
        let (mut to, mut room) = (at + len, CLUE_WORDS * 2);
        while to < said.len() && room >= half_words(&said[to]) && said[to].start - end < CLUE_SECONDS {
            room -= half_words(&said[to]);
            to += 1;
        }
        let (before, after) = (&said[from..at], &said[at + len..to]);
        let mut found: Vec<usize> = before
            .iter()
            .chain(after)
            .flat_map(|s| std::iter::once(&s.text).chain(s.parts.first()))
            .filter_map(|word| self.first.get(word))
            .flatten()
            .copied()
            .filter(|&c| self.all[c].fits(before, after))
            .collect();
        found.sort_unstable();
        found.dedup();
        found
    }
}

/// The run of places around `at` that are `close`.
fn nearby(len: usize, at: usize, close: impl Fn(usize) -> bool) -> std::ops::Range<usize> {
    let from = (0..at).rev().take_while(|&i| close(i)).last().unwrap_or(at);
    let to = (at..len).take_while(|&i| close(i)).last().map_or(at, |i| i + 1);
    from..to
}

fn starts_sentence(tokens: &[Token], at: usize) -> bool {
    at == 0 || tokens[at - 1].after.contains(['.', '!', '?'])
}

/// Puts `word` in place of the heard words, keeping the punctuation around them.
fn replace(words: &[WordTiming], tokens: &[Token], at: std::ops::Range<usize>, word: &str, ending: &str, clue: &str) -> (WordTiming, Option<Correction>) {
    let starts = starts_sentence(tokens, at.start);
    let goes_on = words.get(at.end).is_some_and(|w| w.text.trim().starts_with(char::is_lowercase));
    let (words, tokens) = (&words[at.clone()], &tokens[at]);
    let (first, last) = (&words[0], &words[words.len() - 1]);
    let (before, after) = (&tokens[0].before, &tokens[tokens.len() - 1].after);
    // "On van" becomes "On Ven", not "on Ven".
    let word = match word.split_once(' ') {
        Some((start, rest)) if start.starts_with(char::is_lowercase) && normalize(start) == tokens[0].norm => {
            format!("{} {rest}", first.text.trim().trim_start_matches(before.as_str()))
        }
        // "on van" can become "On Ven" too, but a name such as "mp3" keeps its spelling.
        Some((start, _)) if starts && first.text.trim().trim_start_matches(before.as_str()).starts_with(char::is_uppercase) && start.chars().all(char::is_lowercase) => {
            let mut letters = word.chars();
            letters.next().into_iter().flat_map(char::to_uppercase).chain(letters).collect()
        }
        _ => word.to_string(),
    };
    // "B.O.B." at the end of a sentence needs no second period.
    // Neither does "N. A. S. A." in the middle of one.
    let initials = words.len() > 1 && goes_on && tokens[tokens.len() - 1].is_initial();
    let after = if initials || ending.is_empty() && word.ends_with('.') { after.strip_prefix('.').unwrap_or(after) } else { after };
    let mut text = format!("{before}{word}{ending}{after}");
    let heard = join_words(words).trim().to_string();
    let made = (text != heard).then(|| Correction { start: first.start, heard, word, clue: clue.into() });
    if first.text.starts_with(' ') {
        text.insert(0, ' ');
    }
    (WordTiming { start: first.start, end: last.end, text, probability: first.probability }, made)
}

/// The comparable spelling of each word in `text`.
fn key_of(text: &str) -> Vec<String> {
    split_words(text).iter().map(|w| normalize(w)).filter(|t| !t.is_empty()).collect()
}

fn is_hyphen(c: char) -> bool {
    matches!(c, '-' | '\u{2010}' | '\u{2011}')
}

/// The words of a hyphenated word, or nothing.
fn hyphen_parts(text: &str) -> Vec<String> {
    let parts: Vec<String> = text.split(is_hyphen).map(normalize).filter(|p| !p.is_empty()).collect();
    if parts.len() > 1 { parts } else { Vec::new() }
}

/// The key of a hyphenated spelling written with spaces. Only everyday words, as in
/// "check-in", mean something else with a space.
fn spaced_key(text: &str) -> Option<Vec<String>> {
    if !text.contains(is_hyphen) {
        return None;
    }
    let key = key_of(&text.replace(is_hyphen, " "));
    (key != key_of(text) && !key.iter().all(|w| common_words().contains(w))).then_some(key)
}

/// Scripts without spaces are matched letter by letter, so words of theirs are taken apart
/// here. Every word that follows a space gets one, to put the text together again.
fn single_words(words: &[WordTiming]) -> Vec<WordTiming> {
    let (mut line, mut out) = (String::new(), Vec::with_capacity(words.len()));
    for w in words {
        let before = line.len();
        push_word(&mut line, &w.text);
        let space = if line[before..].starts_with(' ') { " " } else { "" };
        if !w.text.contains(is_spaceless) {
            out.push(WordTiming { text: format!("{space}{}", w.text.trim()), ..w.clone() });
            continue;
        }
        let parts = split_words(&w.text);
        let letters = parts.iter().map(|p| p.chars().count()).sum::<usize>().max(1) as f64;
        let mut start = w.start;
        for (i, part) in parts.iter().enumerate() {
            let end = if i + 1 == parts.len() { w.end } else { start + (w.end - w.start) * part.chars().count() as f64 / letters };
            let text = if i == 0 { format!("{space}{part}") } else { part.clone() };
            out.push(WordTiming { start, end, text, probability: w.probability });
            start = end;
        }
    }
    out
}

/// Keeps only the spaces that [`push_word`] needs to be told about.
fn without_extra_spaces(mut words: Vec<WordTiming>) -> Vec<WordTiming> {
    for i in 0..words.len() {
        let text = words[i].text.trim();
        let before = i.checked_sub(1).map_or("", |b| words[b].text.as_str());
        words[i].text = if words[i].text.starts_with(' ') { after_space(before, text) } else { text.to_string() };
    }
    words
}

/// Whether the `len` words at `at` can be a word of their own. Without spaces it is hard
/// to tell, so a short spelling must not be part of a longer run of the same letters.
fn stands_alone(tokens: &[Token], at: usize, len: usize) -> bool {
    let kana = |c: char| match c {
        '\u{3041}'..='\u{309F}' => 1,
        '\u{30A1}'..='\u{30FF}' | '\u{31F0}'..='\u{31FF}' | '\u{FF66}'..='\u{FF9F}' => 2,
        _ => 0,
    };
    let apart = |left: &Token, right: &Token| {
        let (Some(a), Some(b)) = (left.norm.chars().next_back(), right.norm.chars().next()) else { return true };
        let touching = left.after.is_empty() && right.before.is_empty() && !right.spaced && is_spaceless(a) && is_spaceless(b);
        !touching || (len > 1 && !(kana(a) == 2 && kana(b) == 2) && !(len < 3 && kana(a) == 1 && kana(b) == 1))
    };
    (at == 0 || apart(&tokens[at - 1], &tokens[at])) && tokens.get(at + len).is_none_or(|next| apart(&tokens[at + len - 1], next))
}

/// What to look up for these tokens, with the ending to keep: "Farah's" is looked up
/// as it is and as "Farah" with `'s`, and "jetpack-cat" also as "jetpack cat".
fn keys(tokens: &[Token]) -> Vec<(Vec<String>, &'static str)> {
    let mut keys = endings(tokens, spelling(tokens));
    if tokens.iter().any(|t| !t.parts.is_empty()) {
        let spaced = tokens.iter().flat_map(|t| if t.parts.is_empty() { vec![t.norm.clone()] } else { t.parts.clone() });
        keys.extend(endings(tokens, spaced.collect()));
    }
    keys
}

fn endings(tokens: &[Token], key: Vec<String>) -> Vec<(Vec<String>, &'static str)> {
    let last = &tokens[tokens.len() - 1];
    let owner = last.possessive.as_ref().map(|stem| {
        let mut key = key.clone();
        if let Some(end) = key.last_mut() {
            end.truncate(end.len() - (last.norm.len() - stem.len()));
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
    /// The words of a hyphenated word.
    parts: Vec<String>,
    /// Whether it is known to follow a space.
    spaced: bool,
    start: f64,
    end: f64,
}

impl Token {
    fn new(w: &WordTiming) -> Self {
        let text = w.text.trim();
        let core = text.trim_matches(|c: char| !is_letter(c));
        let at = text.find(core).unwrap_or(0);
        let stem = core.strip_suffix("'s").or_else(|| core.strip_suffix("\u{2019}s"));
        Self {
            before: text[..at].to_string(),
            after: text[at + core.len()..].to_string(),
            norm: normalize(core),
            possessive: stem.map(normalize).filter(|s| !s.is_empty()),
            parts: hyphen_parts(core),
            spaced: w.text.starts_with(' '),
            start: w.start,
            end: w.end,
        }
    }

    fn is_initial(&self) -> bool {
        self.after == "." && self.norm.chars().count() == 1
    }

    fn is_common(&self) -> bool {
        let words = common_words();
        words.contains(&self.norm) || self.possessive.as_ref().is_some_and(|s| words.contains(s))
    }
}

fn common_words() -> &'static HashSet<String> {
    static WORDS: OnceLock<HashSet<String>> = OnceLock::new();
    WORDS.get_or_init(|| include_str!("common_words.txt").split_whitespace().map(normalize).collect())
}

/// Letters and digits, and the marks that change a word in scripts such as Thai and Hindi.
fn is_letter(c: char) -> bool {
    c.is_alphanumeric() || is_spaceless(c) || is_indic_sign(c)
}

/// The signs of Indian scripts that join two letters or make another letter. The vowel signs
/// count as letters already.
fn is_indic_sign(c: char) -> bool {
    matches!(c,
        '\u{093C}' | '\u{094D}' | '\u{09BC}' | '\u{09CD}' | '\u{0A3C}' | '\u{0A4D}' | '\u{0ABC}' | '\u{0ACD}' | '\u{0B3C}' | '\u{0B4D}'
        | '\u{0BCD}' | '\u{0C3C}' | '\u{0C4D}' | '\u{0CBC}' | '\u{0CCD}' | '\u{0D4D}' | '\u{0DCA}')
}

/// A letter that can also be written as another one and a sign, taken apart.
fn with_sign(c: char) -> [Option<char>; 2] {
    const LETTERS: &str = "\u{0958}\u{0915}\u{0959}\u{0916}\u{095A}\u{0917}\u{095B}\u{091C}\u{095C}\u{0921}\u{095D}\u{0922}\u{095E}\u{092B}\u{095F}\u{092F}\
        \u{0929}\u{0928}\u{0931}\u{0930}\u{0934}\u{0933}\u{09DC}\u{09A1}\u{09DD}\u{09A2}\u{09DF}\u{09AF}\u{0A33}\u{0A32}\u{0A36}\u{0A38}\
        \u{0A59}\u{0A16}\u{0A5A}\u{0A17}\u{0A5B}\u{0A1C}\u{0A5E}\u{0A2B}\u{0B5C}\u{0B21}\u{0B5D}\u{0B22}";
    if !('\u{0929}'..='\u{0B5D}').contains(&c) {
        return [Some(c), None];
    }
    let sign = match c {
        ..='\u{097F}' => '\u{093C}',
        ..='\u{09FF}' => '\u{09BC}',
        ..='\u{0A7F}' => '\u{0A3C}',
        _ => '\u{0B3C}',
    };
    let mut pairs = LETTERS.chars();
    while let (Some(whole), Some(letter)) = (pairs.next(), pairs.next()) {
        if whole == c {
            return [Some(letter), Some(sign)];
        }
    }
    [Some(c), None]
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
    text.chars().flat_map(char::to_lowercase).filter(|&c| is_letter(c)).map(plain_letter).flat_map(with_sign).flatten().collect()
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

    fn vocab(json: &str) -> Vocabulary {
        Vocabulary::new([&pack(json)])
    }

    fn segment(text: &str) -> AsrSegment {
        let words = crate::engines::whisper::estimate_word_timings(text, 0.0, 5.0);
        AsrSegment { start: 0.0, end: 5.0, text: text.into(), words }
    }

    /// Like `fix`, for text that isn't only split at spaces.
    fn fix_any(v: &Vocabulary, text: &str) -> String {
        let mut segs = [segment(text)];
        v.correct(&mut segs);
        segs[0].text.clone()
    }

    #[test]
    fn a_space_only_replaces_a_hyphen_where_it_means_the_same() {
        let v = vocab(r#"{"name":"P","words":[
            {"word":"Check-In"},
            {"word":"Spider-Man","maybe":["spy-derman"],"near":["web"]},
            {"word":"Tracer","maybe":["spider man"],"near":["blink"]},
            {"word":"Mercy","maybe":["mur see"],"near":["ana-ult"]}
        ]}"#);
        for (heard, right) in [
            ("please check in the box", "please check in the box"),
            ("a checkin and check-in", "a Check-In and Check-In"),
            // Listed as unclear, so it still needs a clue.
            ("the spider man", "the spider man"),
            ("the spider-man", "the Spider-Man"),
            ("the spy derman web", "the Spider-Man web"),
            ("ana ult mur see", "ana ult Mercy"),
            ("ana-ult mur-see", "ana-ult Mercy"),
        ] {
            assert_eq!(fix(&v, heard), right);
        }
    }

    #[test]
    fn initials_keep_the_end_of_a_sentence() {
        let v = vocab(r#"{"name":"P","words":[{"word":"NASA"}]}"#);
        assert_eq!(fix(&v, "ask N. A. S. A. Now go. N. A. S. A."), "ask NASA. Now go. NASA.");
        assert_eq!(fix(&v, "take N. A. S. today"), "take N. A. S. today");
    }

    #[test]
    fn text_without_spaces_keeps_its_other_words() {
        let v = vocab(r#"{"name":"P","words":[
            {"word":"東京","heard_as":["東教","とうきょう"]},{"word":"アナ","heard_as":["アン"],"maybe":["穴"],"near":["撃って"]},
            {"word":"NASA","heard_as":["ナサ"]},{"word":"ก่อน","heard_as":["กอน"]}
        ]}"#);
        for (heard, right) in [
            ("明日、東教に行きます。", "明日、東京に行きます。"),
            ("今日とうきょうで", "今日東京で"),
            ("これはナサです", "これはNASAです"),
            ("I love 東教 very much", "I love 東京 very much"),
            // Part of a longer name in the same letters.
            ("ランアンドラン", "ランアンドラン"),
            // One letter alone is only sure when nothing touches it.
            ("撃って 穴 撃って", "撃って アナ 撃って"),
            ("撃って穴熊", "撃って穴熊"),
            // Tone marks tell words apart.
            ("ก่อน กอน", "ก่อน ก่อน"),
        ] {
            let mut segs = [segment(heard)];
            let made = v.correct(&mut segs);
            assert_eq!(segs[0].text, right);
            assert_eq!(made.is_empty(), heard == right, "{heard}");
            assert_eq!(join_words(&segs[0].words), right);
            assert!(segs[0].words.windows(2).all(|w| w[0].end <= w[1].start + 1e-9), "{heard}");
        }
    }

    #[test]
    fn spelled_out_initials_match_whatever_their_number() {
        let v = vocab(r#"{"name":"P","words":[{"word":"D.Va"},{"word":"NASA"}]}"#);
        assert_eq!(fix(&v, "ask D. Va now"), "ask D.Va now");
        assert_eq!(fix(&v, "ask N. A. S. A. now"), "ask NASA now");
    }

    #[test]
    fn hyphenated_and_spaced_spellings_are_the_same() {
        let v = vocab(r#"{"name":"P","words":[{"word":"Jetpack Cat"},{"word":"Torbjorn","heard_as":["tor-beyond"]}]}"#);
        let got = [fix(&v, "the jetpack cat"), fix(&v, "the jetpack-cat"), fix(&v, "the tor beyond")];
        assert_eq!(got, ["the Jetpack Cat", "the Jetpack Cat", "the Torbjorn"]);
    }

    #[test]
    fn packs_work_in_languages_without_spaces() {
        let v = vocab(r#"{"name":"P","words":[{"word":"東京","heard_as":["東教"]}]}"#);
        assert_eq!(fix_any(&v, "東教"), "東京");
        assert_eq!(fix_any(&v, "明日東教に行きます"), "明日東京に行きます");
    }

    #[test]
    fn words_far_apart_in_time_are_not_one_name() {
        let v = vocab(r#"{"name":"P","words":[{"word":"Torbjorn","heard_as":["tor beyond"]}]}"#);
        let w = |t: f64, s: &str| WordTiming { start: t, end: t + 0.3, text: s.into(), probability: None };
        let mut segs = [AsrSegment { start: 0.0, end: 21.0, text: "tor beyond".into(), words: vec![w(0.0, "tor"), w(20.0, "beyond")] }];
        v.correct(&mut segs);
        assert_eq!(segs[0].words.len(), 2, "{:?}", segs[0].words);
    }

    /// The sign U+094D makes another word: karma (deed) and karam (grace).
    #[test]
    fn hindi_words_that_differ_by_a_sign_stay_apart() {
        let v = vocab(r#"{"name":"P","words":[{"word":"कर्म"},{"word":"Fakir","heard_as":["फ़कीर"]}]}"#);
        assert_eq!(fix_any(&v, "यह करम है"), "यह करम है");
        assert_eq!(fix_any(&v, "यह कर्म, फ\u{093C}कीर"), "यह कर्म, Fakir");
        assert_eq!(fix_any(&v, "\u{095E}कीर फकीर"), "Fakir फकीर");
    }

    /// One absurdly long spelling must not stall a transcription, whatever is said.
    #[test]
    fn a_very_long_spelling_does_not_stall() {
        for (long, said) in [("word ".repeat(700), "and then we went on "), ("word ".repeat(700), "word word word word word "), ("word ".repeat(64), "word word word word word "), ("a. ".repeat(3000), "a. b. a. b. a. ")] {
            let v = Vocabulary::new([&pack(&format!(r#"{{"name":"P","words":[{{"word":"Name","heard_as":["{long}"]}},{{"word":"Ven","heard_as":["van"]}}]}}"#))]);
            let mut segs = [segment(&(said.repeat(1000) + "van"))];
            let t = std::time::Instant::now();
            v.correct(&mut segs);
            assert!(t.elapsed().as_secs() < 5, "{:?} for {said}", t.elapsed());
            assert!(segs[0].text.ends_with(" Ven"));
        }
    }

    /// The limit doesn't touch spellings somebody would write.
    #[test]
    fn long_spellings_within_the_limit_still_match() {
        let long = (0..MAX_SPELLING).map(|i| format!("w{i}")).collect::<Vec<_>>().join(" ");
        let v = vocab(&format!(r#"{{"name":"P","words":[{{"word":"Name","heard_as":["{long}"]}}]}}"#));
        assert_eq!(fix(&v, &format!("so {long} came")), "so Name came");
    }

    /// Whatever a pack does, words it doesn't list stay, in order, and times never go backwards.
    #[test]
    fn random_packs_never_lose_other_words() {
        let mut seed: u64 = 0x1234_5678_9ABC_DEF1;
        let mut next = move |n: usize| { seed ^= seed << 13; seed ^= seed >> 7; seed ^= seed << 17; (seed % n as u64) as usize };
        let said = ["fire", "Farah's", "tor", "beyond", "(D.", "Va)", "—", "x1", "x2,", "x3.", "É", "\"far\"", "bola", "shot", "...", "B.O.B.", "half"];
        let v = vocab(r#"{"name":"C","near":["_ half"],"words":[
            {"word":"Pharah","heard_as":"Farah","maybe":["fire","far","fire half"],"near":["shot _","bola"],"not_near":["x1 _"]},
            {"word":"Freja","maybe":["fire","Farah","half"],"near":["bola shot"]},
            {"word":"D.Va"},{"word":"Torbjorn","heard_as":["tor beyond","tor"]},{"word":"B.O.B."}]}"#);
        for case in 0..20_000 {
            let mut t = 0.0;
            let mut segs: Vec<AsrSegment> = (0..1 + next(4)).map(|_| {
                let words: Vec<WordTiming> = (0..next(9)).map(|_| { t += next(20) as f64 / 10.0; WordTiming { start: t, end: t + 0.1, text: said[next(said.len())].into(), probability: None } }).collect();
                AsrSegment { start: t, end: t, text: words.iter().map(|w| w.text.as_str()).collect::<Vec<_>>().join(" "), words }
            }).collect();
            let keep = |s: &[AsrSegment]| s.iter().flat_map(|s| &s.words).map(|w| normalize(&w.text)).filter(|w| ["x1", "x2", "x3", "e", "bola", "shot"].contains(&w.as_str())).collect::<Vec<_>>();
            let before = keep(&segs);
            v.correct(&mut segs);
            assert_eq!(keep(&segs), before, "case {case}");
            for s in &segs {
                assert!(s.words.windows(2).all(|w| w[0].start <= w[1].start), "case {case}");
                assert_eq!(s.text, s.words.iter().map(|w| w.text.as_str()).collect::<Vec<_>>().join(" "), "case {case}");
            }
        }
    }

    #[test]
    fn a_huge_pack_on_a_long_transcript_is_quick() {
        let words: Vec<PackWord> = (0..20_000).map(|i| PackWord {
            word: format!("Name{i}"), heard_as: vec![format!("nome{i} x")],
            sounds_like: vec![format!("k{}r{}t", ["a", "e", "o"][i % 3], ["a", "e", "u"][i % 3])],
            maybe: vec!["fire".into()], near: vec!["zzz".into()], ..Default::default()
        }).collect();
        let v = Vocabulary::new([&WordPack { name: "big".into(), words, ..Default::default() }]);
        let mut segs: Vec<AsrSegment> = (0..500).map(|i| {
            let text = "the carat fire went nome7 x over there and karet again";
            let s = i as f64 * 5.0;
            AsrSegment { start: s, end: s + 5.0, text: text.into(), words: crate::engines::whisper::estimate_word_timings(text, s, s + 5.0) }
        }).collect();
        let t = std::time::Instant::now();
        v.correct(&mut segs);
        assert!(t.elapsed().as_secs() < 10, "{:?}", t.elapsed());
    }

    /// 5000 different names, a 60,000 word transcript (about six hours).
    #[test]
    fn a_big_ordinary_pack_is_quick() {
        let name = |i: usize| -> String { (0..4).map(|k| { let n = i / 14usize.pow(k) + k as usize * 3; [["ba","de","fi"],["go","hu","ja"],["ke","li","mo"],["nu","pa","re"],["si","to","vu"]][n % 5][n % 3] }).collect() };
        let words: Vec<PackWord> = (0..5000).map(|i| PackWord { word: name(i), sounds_like: vec![name(i + 7)], heard_as: vec![format!("{} {}", name(i), i)], maybe: vec![format!("m{}", i % 2000)], near: vec!["near _".into()], ..Default::default() }).collect();
        let v = Vocabulary::new([&WordPack { name: "big".into(), words, ..Default::default() }]);
        let mut segs: Vec<AsrSegment> = (0..6000).map(|i| {
            let text = format!("so then {} went near m{} and {} said it again", name(i), i % 2500, name(i * 3));
            let s = i as f64 * 4.0;
            AsrSegment { start: s, end: s + 4.0, words: crate::engines::whisper::estimate_word_timings(&text, s, s + 4.0), text }
        }).collect();
        let t = std::time::Instant::now();
        v.correct(&mut segs);
        assert!(t.elapsed().as_secs() < 20, "{:?}", t.elapsed());
    }
}

/// Hostile packs and texts: nothing crashes, words stay in order, and a second pass changes nothing more
/// than the first did to the number of words.
#[test]
fn odd_packs_and_texts_never_crash() {
    const BITS: [&str; 34] = ["a", "A.", "N.", "S.", "'s", "x's", "İ", "ß", "ŉ", "ﬃ", "-", "a-b", "‑", "_", "_ a", "a _ b", "東京", "タワー", "ー", "क़", "\u{94D}", "e\u{301}", "👩‍👩‍👧",
        "\u{202E}abc", "\u{0}", "bob", "Bob's", "BOB’S", "on van", "the", "1980", "...", "(bob)", "tor-beyond"];
    let mut seed = 0x1234_5678_9ABC_DEFu64;
    let mut rnd = |n: usize| { seed ^= seed << 13; seed ^= seed >> 7; seed ^= seed << 17; (seed % n as u64) as usize };
    let end = std::time::Instant::now() + std::time::Duration::from_secs(3);
    let mut runs = 0;
    while std::time::Instant::now() < end {
        let mut some = |most: usize| { let n = rnd(most + 1); (0..n).map(|_| { let k = 1 + rnd(3); (0..k).map(|_| BITS[rnd(BITS.len())]).collect::<Vec<_>>().join([" ", "", "-"][rnd(3)]) }).collect::<Vec<String>>() };
        let words: Vec<serde_json::Value> = some(6).into_iter().map(|w| serde_json::json!({"word": w, "sounds_like": some(2), "heard_as": some(3), "maybe": some(3), "near": some(3), "not_near": some(1)})).collect();
        let texts = some(40);
        let Ok(pack) = WordPack::from_json(&serde_json::json!({"name": "x", "near": some(2), "words": words}).to_string()) else { continue };
        let vocab = Vocabulary::new([&pack]);
        let mut segments: Vec<AsrSegment> = texts.chunks(5).enumerate().map(|(i, t)| {
            let at = i as f64 * 5.0;
            let words = t.iter().enumerate().map(|(k, w)| WordTiming { start: at + k as f64, end: at + k as f64 + 0.9, text: w.clone(), probability: None }).collect();
            AsrSegment { start: at, end: at + 5.0, text: t.join(" "), words }
        }).collect();
        vocab.correct(&mut segments);
        for s in &segments {
            assert!(s.words.windows(2).all(|w| w[0].start <= w[1].start && w[0].end <= w[1].end + 1e-9), "{s:?}\n{pack:?}");
        }
        runs += 1;
    }
    eprintln!("{runs} packs");
}
