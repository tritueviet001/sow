/* Deterministic RNG. splitmix64, matching json2bin's shuffle RNG so the
 * whole project has one documented generator. This is a deliberate deviation
 * from the PyTorch trainer, which samples batch offsets with
 * np.random.default_rng([seed, step]) -- the batch ORDER therefore differs from
 * the reference. See README "Khác biệt có chủ ý". */
#include "sow.h"
#include <math.h>

uint64_t sow_splitmix64(uint64_t *state) {
    uint64_t z = (*state += 0x9E3779B97F4A7C15ull);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
}

/* Mix two counters into a stream seed, so (seed, step) fully determines a batch
 * the way the reference's default_rng([seed, step]) does. */
uint64_t sow_rng_seed(uint64_t a, uint64_t b) {
    uint64_t s = a * 0x9E3779B97F4A7C15ull + b * 0xD1342543DE82EF95ull;
    return sow_splitmix64(&s);
}

float sow_rand_uniform(uint64_t *state) {
    return (float)(sow_splitmix64(state) >> 40) * 0x1.0p-24f;
}

float sow_rand_normal(uint64_t *state) {
    float u1 = sow_rand_uniform(state);
    float u2 = sow_rand_uniform(state);
    if (u1 < 1e-7f) u1 = 1e-7f;
    return sqrtf(-2.0f * logf(u1)) * cosf(6.283185307179586f * u2);
}
