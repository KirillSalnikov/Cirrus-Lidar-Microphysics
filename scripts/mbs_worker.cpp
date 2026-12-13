// Narrow interface to MBS-fast's fixed-orientation CPU calculation.
// Link against a matching MBS-fast build, without modifying that tree.
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <memory>
#include <string>
#include <unistd.h>

#include "TracerPO.h"
#include "HandlerPO.h"

static void trace(double re, double im, double wave, int depth, int grid, double cutoff) {
    std::unique_ptr<Particle> ice(new Particle());
    ice->SetFromFile("ice.dat");
    ice->SetRefractiveIndex(::complex(re, im));
    Tracks tracks{};
    TracerPO tracer(ice.get(), depth, "out");
    // In the local build the CLI owns these three allocations.
    std::unique_ptr<Scattering> scattering(tracer.m_scattering);
    scattering->m_traceMaxBeams = 1500000;
    scattering->m_traceCutoffImportanceRel = cutoff;
    HandlerPO handler(ice.get(), &tracer.m_incidentLight, grid, wave);
    std::unique_ptr<matrix> lp(handler.m_Lp), ln(handler.m_Ln);
    handler.isCoh = true;
    handler.SetGpuEnabled(false);
    handler.SetFftEnabled(false);
    handler.SetFullOnly(true);
    handler.m_legacySign = false;
    handler.useKarczewski = false;
    handler.outputJones = false;
    handler.SetScatteringSphere(ScatteringRange(0, DegToRad(180.0), 1, grid));
    handler.SetTracks(&tracks);
    handler.SetAbsorptionAccounting(im != 0.0);
    handler.SetAbsorptionPointCount(1);
    tracer.shadowOff = false;
    tracer.SetIsOutputGroups(false);
    tracer.SetHandler(&handler);
    tracer.TraceFixed(0, 0);
}

int main(int argc, char **argv) {
    if (argc != 7) return 2;
    const double re = std::stod(argv[1]), im = std::stod(argv[2]), wave = std::stod(argv[3]);
    const int depth = std::stoi(argv[4]), grid = std::stoi(argv[5]);
    const double cutoff = std::stod(argv[6]);
    if (depth < 0 || depth > 12 || (grid != 1 && grid != 180) ||
        wave <= 0 || re <= 1 || im < 0 || cutoff < 0) return 2;
    std::string request;
    // A worker processes one file at a time in its own temporary directory.
    while (std::getline(std::cin, request)) {
        if (request != "trace") return 2;
        try {
            alarm(90);
            trace(re, im, wave, depth, grid, cutoff);
            alarm(0);
            std::cout << "done" << std::endl;
        } catch (const std::exception &error) {
            std::cerr << error.what() << std::endl;
            return 1;
        }
    }
}

// An id contains the (facet + 1) digits of a path in base (nFacets + 1),
// followed by a zero. Decode short paths with native integer divmod. The
// original MBS decoder handles longer ids, including nonstandard cases.
#ifdef CIRRUS_TRACK_ABI
extern "C" void mbs_track(const Beam&, int, std::vector<int>&)
    asm("__real_" CIRRUS_TRACK_ABI);
extern "C" void native_track(const Beam&, int, std::vector<int>&)
    asm("__wrap_" CIRRUS_TRACK_ABI);
template<class UInt>
void decode(UInt id, unsigned base, int length, std::vector<int> &track) {
    id /= base;
    const auto offset = track.size();
    track.resize(offset + length);
    for (int j = length - 1; j >= 0; --j) {
        track[offset + j] = int(id % base) - 1;
        id /= base;
    }
}
void native_track(const Beam &beam, int facets, std::vector<int> &track) {
    const auto &id = beam.id;
    if (id.getSign() >= 0 && beam.nActs >= 0 && beam.nActs <= 32 && facets > 0) {
        if (id.getLength() <= 1) {
            decode(id.getBlock(0), facets + 1, beam.nActs + 1, track);
            return;
        }
        if (id.getLength() == 2) {
            const __uint128_t n = (__uint128_t(id.getBlock(1)) << BigUnsigned::N) | id.getBlock(0);
            decode(n, facets + 1, beam.nActs + 1, track);
            return;
        }
    }
    mbs_track(beam, facets, track);
}
#endif
