use rust_tokenizers::tokenizer::{BertTokenizer, Tokenizer};
use rust_tokenizers::vocab::{BertVocab, Vocab};
use std::{
    collections::{HashMap, HashSet},
    fmt::Display,
};

pub struct Graph {
    n: usize,
    pagerank_map: HashMap<String, f32>,
}

impl Graph {
    pub fn new(tokens: &[String], stop: &HashSet<String>, ngram_size: usize) -> Self {
        let n = tokens.len();
        let mut tokens_map: HashMap<String, Vec<(String, f32)>> = HashMap::new();

        let bow = Self::compute_bow(tokens, stop);

        // Process overlapping windows of tokens to create n-grams
        for i in 0..tokens.len() - ngram_size + 1 {
            if i + ngram_size <= tokens.len() {
                let ngram1 = &tokens[i..i + ngram_size];

                // Compare with other n-grams
                for j in i + 1..tokens.len() - ngram_size + 1 {
                    let ngram2 = &tokens[j..j + ngram_size];

                    let sim = Self::cosine_similarity(ngram1, ngram2, &bow);
                    let ngram1_str = ngram1.join(" ");
                    let ngram2_str = ngram2.join(" ");

                    tokens_map
                        .entry(ngram1_str)
                        .or_insert(Vec::new())
                        .push((ngram2_str, sim));
                }
            }
        }

        let pagerank_map = Self::pagerank(&tokens_map, 0.85, 30, 0.0001);

        Self {
            n,
            pagerank_map,
        }
    }

    // Bag of words
    fn compute_bow(words: &[String], stop: &HashSet<String>) -> HashMap<String, usize> {
        let mut map: HashMap<String, usize> = HashMap::new();

        for word in words {
            if stop.contains(word) {
                continue;
            }
            *map.entry(word.into()).or_insert(0) += 1
        }

        map
    }

    fn cosine_similarity(
        ngram1: &[String],
        ngram2: &[String],
        bow: &HashMap<String, usize>,
    ) -> f32 {
        if ngram1.len() != ngram2.len() {
            return 0.0;
        }

        let v1: Vec<usize> = ngram1.iter().map(|g| *bow.get(g).unwrap_or(&0)).collect();
        let v2: Vec<usize> = ngram2.iter().map(|g| *bow.get(g).unwrap_or(&0)).collect();

        let v1_mod = vector_module(&v1);
        let v2_mod = vector_module(&v2);
        if v1_mod == 0.0 || v2_mod == 0.0 {
            return 0.0;
        }

        multiply_vectors(&v1, &v2) as f32 / (v1_mod * v2_mod)
    }

    fn pagerank(
        tokens: &HashMap<String, Vec<(String, f32)>>,
        damping: f32,
        max_iterations: usize,
        convergence_threshold: f32,
    ) -> HashMap<String, f32> {
        let n = tokens.len() as f32;
        if n == 0.0 {
            return HashMap::new();
        }
        let random_factor = (1.0 - damping) / n as f32;

        // Initialize probability for each token
        let mut ranks: HashMap<String, f32> = tokens.keys().map(|k| (k.clone(), 1.0 / n)).collect();

        // Precompute normalized out-weights
        let mut out_sum: HashMap<&String, f32> = HashMap::new();
        for (u, edges) in tokens {
            let s: f32 = edges.iter().map(|(_, w)| *w).sum();
            out_sum.insert(u, if s > 0.0 { s } else { 1.0 }); // avoid div-by-zero
        }

        for _ in 0..max_iterations {
            let mut acc: HashMap<String, f32> = HashMap::new();

            for (u, edges) in tokens {
                let ru = *ranks.get(u).unwrap_or(&0.0);
                let denom = *out_sum.get(u).unwrap_or(&1.0);
                for (v, w) in edges {
                    *acc.entry(v.clone()).or_insert(0.0) += ru * (w / denom);
                }
            }

            // Finish update
            let mut delta = 0.0;
            for k in tokens.keys() {
                let new_val = random_factor + damping * acc.get(k).copied().unwrap_or(0.0);
                delta += (ranks.get(k).copied().unwrap_or(0.0) - new_val).abs();
                ranks.insert(k.clone(), new_val);
            }

            if delta < convergence_threshold {
                break;
            }
        }

        ranks
    }
}

impl Display for Graph {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        writeln!(f, "Graph with {} tokens", self.n)?;

        // Collect and sort pagerank values in descending order
        let mut sorted_items: Vec<(&String, &f32)> = self.pagerank_map.iter().collect();
        sorted_items.sort_by(|a, b| b.1.partial_cmp(a.1).unwrap_or(std::cmp::Ordering::Equal));

        for (token, weight) in sorted_items {
            writeln!(f, "{} -> {}", token, weight)?;
        }
        Ok(())
    }
}

fn multiply_vectors(v1: &[usize], v2: &[usize]) -> usize {
    if v1.len() != v2.len() {
        return 0;
    }

    let mut total = 0;

    for i in 0..v1.len() {
        total += v1[i] * v2[i];
    }

    total
}

fn vector_module(v: &[usize]) -> f32 {
    (multiply_vectors(v, v) as f32).sqrt()
}

pub fn tokenize(text: &str) -> Vec<String> {
    let vocab_path = "vocab.txt";
    let vocab = BertVocab::from_file(&vocab_path).unwrap();

    // ⚠️ Match these to your vocab:
    // - mBERT / spanish-wwm-cased => lowercase=false, strip_accents=false
    // - bert-base-uncased         => lowercase=true,  strip_accents=true
    let lowercase = false;
    let strip_accents = false;

    let tokenizer = BertTokenizer::from_existing_vocab(vocab, lowercase, strip_accents);

    // Use tokenize() (wordpieces), not encode(). No special tokens are added here.
    tokenizer
        .tokenize(text)
        .into_iter()
        // If you later switch to encode(), strip special tokens:
        // .filter(|t| t != "[CLS]" && t != "[SEP]" && t != "[PAD]")
        .collect()
}
