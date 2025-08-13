
use textrank::{Graph, tokenize};
use std::collections::HashSet;

fn english_stop() -> HashSet<String> {
    // start tiny; expand later
    ["the","a","an","and","or","to","of","in","on","for","is","are","it","that","with","as","by","at","be"]
        .into_iter().map(|s| s.to_string()).collect()
}

fn main() {
    let text = r#"Hurricane Gilbert swept toward the Dominican Republic Sunday,
    and the Civil Defense alerted its heavily populated south coast to prepare for high winds,
    heavy rains, and high seas. The National Hurricane Center in Miami reported its position at 2 a.m.
    Sunday at latitude 16.1 north, longitude 67.5 west, about 140 miles south of Ponce, Puerto Rico,
    and 200 miles southeast of Santo Domingo. The National Weather Service in San Juan, Puerto Rico,
    said Gilbert was moving westward at 15 mph with a broad area of cloudiness and heavy weather
    rotating around the center of the storm. Strong winds associated with Gilbert brought coastal flooding,
    strong southeast winds, and up to 12 feet of water to Puerto Rico’s south coast. Tropical storm Gilbert
    formed in the eastern Caribbean and strengthened into a hurricane Saturday night. A flash flood watch was
    issued for Puerto Rico and the Virgin Islands until at least 6 p.m. Sunday. Meanwhile, Hurricane Florence
    was downgraded to a tropical storm as it moved inland from the U.S. Gulf Coast. Residents returned home to
    find little damage from the 90 mph winds and heavy rain. Florence, the sixth named storm of the 1988 Atlantic
    season, was the second hurricane that year; the first, Debby, reached minimal hurricane strength before hitting
    the Mexican coast last month."#;

    let toks = tokenize(text);
    let g = Graph::new(&toks, &english_stop(), 6);

    println!("{}", g);
}
