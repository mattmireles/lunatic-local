// Compare two raw F32 logits dumps: cosine, max abs, top1 match, KL(ref||cand), ref/cand top margins.
#include <cmath>
#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <vector>
#include <algorithm>
int main(int argc, char **argv) {
    if (argc != 3) { fprintf(stderr, "usage: logits_compare ref.f32 cand.f32\n"); return 2; }
    auto load = [](const char *p) {
        std::ifstream f(p, std::ios::binary | std::ios::ate);
        if (!f) { fprintf(stderr, "open %s failed\n", p); exit(2); }
        size_t n = f.tellg() / 4; f.seekg(0);
        std::vector<float> v(n); f.read((char*)v.data(), n * 4);
        return v;
    };
    auto a = load(argv[1]), b = load(argv[2]);
    if (a.size() != b.size() || a.empty()) { fprintf(stderr, "size mismatch\n"); return 2; }
    double dot = 0, na = 0, nb = 0, maxd = 0, nll = 0;
    size_t ia = 0, ib = 0;
    for (size_t i = 0; i < a.size(); ++i) {
        dot += (double)a[i] * b[i]; na += (double)a[i] * a[i]; nb += (double)b[i] * b[i];
        maxd = std::max(maxd, (double)std::fabs(a[i] - b[i]));
        if (a[i] > a[ia]) ia = i;
        if (b[i] > b[ib]) ib = i;
    }
    // Log-softmax KL(ref||cand) and NLL of ref top token under cand.
    double ma = *std::max_element(a.begin(), a.end()), mb = *std::max_element(b.begin(), b.end());
    long double za = 0, zb = 0;
    for (size_t i = 0; i < a.size(); ++i) { za += expl((long double)a[i] - ma); zb += expl((long double)b[i] - mb); }
    long double kl = 0;
    for (size_t i = 0; i < a.size(); ++i) {
        long double pa = expl((long double)a[i] - ma) / za;
        long double lb = (long double)b[i] - mb - logl(zb);
        long double la = (long double)a[i] - ma - logl(za);
        if (pa > 0) kl += pa * (la - lb);
    }
    nll = -(double)((long double)b[ia] - mb - logl(zb));
    double sa = 0, sb = 0; // top2 for margins
    double m2a = -1e30, m2b = -1e30;
    for (size_t i = 0; i < a.size(); ++i) {
        if (i != ia) m2a = std::max(m2a, (double)a[i]);
        if (i != ib) m2b = std::max(m2b, (double)b[i]);
    }
    double cos = dot / std::sqrt(na * nb);
    printf("{\"n\":%zu,\"cosine\":%.12g,\"max_abs\":%.9g,\"top1_ref\":%zu,\"top1_cand\":%zu,\"top1_match\":%s,\"kl\":%.9g,\"nll_ref_top\":%.9g,\"margin_ref\":%.9g,\"margin_cand\":%.9g}\n",
        a.size(), cos, maxd, ia, ib, ia == ib ? "true" : "false", (double)kl, nll, (double)a[ia] - m2a, (double)b[ib] - m2b);
    return 0;
}
