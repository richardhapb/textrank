use std::{
    collections::{HashMap, HashSet},
    fmt::Display,
};

pub struct Graph {
    n: usize,
    tokens_map: HashMap<String, Vec<(String, f32)>>,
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
            tokens_map,
            pagerank_map,
        }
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

    fn pagerank(
        tokens: &HashMap<String, Vec<(String, f32)>>,
        damping: f32,
        max_iterations: usize,
        convergence_threshold: f32,
    ) -> HashMap<String, f32> {
        let mut ranks = HashMap::new();
        tokens.iter().for_each(|(t, _)| {
            ranks.insert(t.clone(), 1.0 / t.len() as f32);
        });

        let mut reverse: HashMap<&String, Vec<(&String, &f32)>> = HashMap::new();

        // Create a reverse directed graph, from target to source
        for (source, params) in tokens {
            for (target, weight) in params {
                reverse
                    .entry(target)
                    .or_insert(Vec::new())
                    .push((source, weight));
            }
        }

        let n = tokens.len();
        let random_factor = 1.0 - damping / n as f32;

        for (source, params) in tokens {
            let mut total = ranks.get(source).unwrap_or(&0.0);
            if let Some(inbound) = reverse.get(source) {
                let mut rank = random_factor;
                for (target, tparams) in inbound {
                    let n_outbounds = inbound.len();
                    let prj: f32 = tokens.get(*target).map(|links| links.iter().map(|(_, w)| *w).sum()).unwrap_or(1.0);

                    rank += damping * prj / n_outbounds as f32;
                }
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
    // Split the text into individual tokens
    let tokens: Vec<String> = text
        .split(|c: char| !c.is_alphanumeric())
        .filter(|c| !c.is_empty())
        .map(|c| c.to_lowercase())
        .collect();

    // Return individual tokens, n-grams will be created in the Graph implementation
    tokens
}
