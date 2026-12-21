//! MT19937 exactly as CPython's `random.seed(int)` / `random.random()` use it.

const N: usize = 624;
const M: usize = 397;

pub struct Mt {
    mt: [u32; N],
    index: usize,
}

impl Mt {
    fn init_genrand(s: u32) -> Mt {
        let mut mt = [0u32; N];
        mt[0] = s;
        for i in 1..N {
            mt[i] = 1812433253u32
                .wrapping_mul(mt[i - 1] ^ (mt[i - 1] >> 30))
                .wrapping_add(i as u32);
        }
        Mt { mt, index: N }
    }

    /// `random.seed(n)` for 0 <= n < 2**32: CPython seeds init_by_array with the one-word key [n].
    pub fn from_seed(seed: u32) -> Mt {
        let key = [seed];
        let mut m = Mt::init_genrand(19650218);
        let (mut i, mut j) = (1usize, 0usize);
        let mut k = N.max(key.len());
        while k > 0 {
            let prev = m.mt[i - 1] ^ (m.mt[i - 1] >> 30);
            m.mt[i] = (m.mt[i] ^ prev.wrapping_mul(1664525))
                .wrapping_add(key[j])
                .wrapping_add(j as u32);
            i += 1;
            j += 1;
            if i >= N {
                m.mt[0] = m.mt[N - 1];
                i = 1;
            }
            if j >= key.len() {
                j = 0;
            }
            k -= 1;
        }
        k = N - 1;
        while k > 0 {
            let prev = m.mt[i - 1] ^ (m.mt[i - 1] >> 30);
            m.mt[i] = (m.mt[i] ^ prev.wrapping_mul(1566083941)).wrapping_sub(i as u32);
            i += 1;
            if i >= N {
                m.mt[0] = m.mt[N - 1];
                i = 1;
            }
            k -= 1;
        }
        m.mt[0] = 0x8000_0000;
        m.index = N;
        m
    }

    fn next_u32(&mut self) -> u32 {
        if self.index >= N {
            const UPPER: u32 = 0x8000_0000;
            const LOWER: u32 = 0x7fff_ffff;
            const MATRIX_A: u32 = 0x9908_b0df;
            for kk in 0..N {
                let y = (self.mt[kk] & UPPER) | (self.mt[(kk + 1) % N] & LOWER);
                let mag = if y & 1 == 1 { MATRIX_A } else { 0 };
                self.mt[kk] = self.mt[(kk + M) % N] ^ (y >> 1) ^ mag;
            }
            self.index = 0;
        }
        let mut y = self.mt[self.index];
        self.index += 1;
        y ^= y >> 11;
        y ^= (y << 7) & 0x9d2c_5680;
        y ^= (y << 15) & 0xefc6_0000;
        y ^= y >> 18;
        y
    }

    /// `random.random()`: a 53-bit float in [0, 1).
    pub fn random(&mut self) -> f64 {
        let a = (self.next_u32() >> 5) as f64;
        let b = (self.next_u32() >> 6) as f64;
        (a * 67108864.0 + b) * (1.0 / 9007199254740992.0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // Values from CPython 3.12: random.seed(n); random.random()
    #[test]
    fn matches_cpython() {
        let cases: [(u32, f64); 4] = [(0, 0.8444218515250481), (1, 0.13436424411240122), (12345, 0.41661987254534116), (4294967295, 0.6353574441341173)];
        for (seed, want) in cases {
            assert_eq!(Mt::from_seed(seed).random().to_bits(), want.to_bits(), "seed {seed}");
        }
    }
}
