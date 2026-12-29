//! Small blocking HTTP client with retries.

use anyhow::{anyhow, Result};
use std::{thread::sleep, time::Duration};

const ATTEMPTS: u32 = 5;

pub struct Http {
    agent: ureq::Agent,
}

impl Default for Http {
    fn default() -> Self {
        let config = ureq::Agent::config_builder()
            .timeout_global(Some(Duration::from_secs(90)))
            .user_agent("weather-research-client/1.0")
            .build();
        Self { agent: config.into() }
    }
}

impl Http {
    /// Downloads a URL. Timeouts, 429 and 5xx answers are retried with a growing pause.
    pub fn get(&self, url: &str) -> Result<Vec<u8>> {
        let mut attempt = 1;
        loop {
            let error = match self.agent.get(url).call() {
                Ok(mut response) => match response.body_mut().with_config().limit(256 << 20).read_to_vec() {
                    Ok(body) => return Ok(body),
                    Err(e) => e,
                },
                Err(e) => e,
            };
            let pause = match &error {
                ureq::Error::StatusCode(429) => 61,
                ureq::Error::StatusCode(code) if *code < 500 => 0,
                _ => 2u64 << attempt,
            };
            if pause == 0 || attempt == ATTEMPTS {
                let host = url.split('/').nth(2).unwrap_or(url);
                return Err(anyhow!("{host}: {error} (attempt {attempt})"));
            }
            sleep(Duration::from_secs(pause));
            attempt += 1;
        }
    }

    pub fn get_text(&self, url: &str) -> Result<String> {
        Ok(String::from_utf8(self.get(url)?)?)
    }

    pub fn get_json(&self, url: &str) -> Result<serde_json::Value> {
        Ok(serde_json::from_slice(&self.get(url)?)?)
    }
}
