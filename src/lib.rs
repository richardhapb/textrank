use std::{
    collections::{HashMap, HashSet},
    fmt::Display,
};

pub struct Graph {
    n: usize,
    tokens_map: HashMap<String, Vec<(String, f32)>>,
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

        Self { n, tokens_map }
    }

    // Bag of words
    fn compute_bow(words: &[String], stop: &HashSet<String>) -> HashMap<String, usize> {
        let mut map: HashMap<String, usize> = HashMap::new();

        for (i, word) in words.iter().enumerate() {
            if stop.contains(word) {
                continue;
            }

            for w in &words[i..] {
                if word == w {
                    *map.entry(w.into()).or_insert(0) += 1
                }
            }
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

        multiply_vectors(&v1, &v2) as f32 / (v1_mod * v2_mod)
    }
}

impl Display for Graph {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        writeln!(f, "Graph with {} tokens", self.n)?;
        for (token, pairs) in &self.tokens_map {
            for (pair, similarity) in pairs {
                writeln!(f, "{} -> {} (similarity: {:.4})", token, pair, similarity)?;
            }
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
    // Split the text into individual tokens
    let tokens: Vec<String> = text
        .split(|c: char| !c.is_alphanumeric())
        .filter(|c| !c.is_empty())
        .map(|c| c.to_lowercase())
        .collect();

    // Return individual tokens, n-grams will be created in the Graph implementation
    tokens
}
