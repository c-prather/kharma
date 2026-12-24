/*
 *  File: ismr.cpp
 *
 *  BSD 3-Clause License
 *
 *  Copyright (c) 2020, AFD Group at UIUC
 *  All rights reserved.
 *
 *  Redistribution and use in source and binary forms, with or without
 *  modification, are permitted provided that the following conditions are met:
 *
 *  1. Redistributions of source code must retain the above copyright notice, this
 *     list of conditions and the following disclaimer.
 *
 *  2. Redistributions in binary form must reproduce the above copyright notice,
 *     this list of conditions and the following disclaimer in the documentation
 *     and/or other materials provided with the distribution.
 *
 *  3. Neither the name of the copyright holder nor the names of its
 *     contributors may be used to endorse or promote products derived from
 *     this software without specific prior written permission.
 *
 *  THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
 *  AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
 *  IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
 *  DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
 *  FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
 *  DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
 *  SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
 *  CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
 *  OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
 *  OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
 */
#include "ismr.hpp"

#include "domain.hpp"
#include "flux.hpp"
#include "flux_functions.hpp"
#include "grmhd_functions.hpp"
#include "inverter.hpp"
#include "kharma.hpp"
#include "microphysics/eos_kharma/eos_kharma.hpp"
#include "reconstruction.hpp"
#include <stdexcept>

std::shared_ptr<KHARMAPackage> ISMR::Initialize(
    ParameterInput* pin, std::shared_ptr<Packages_t>& packages)
{
    auto pkg = std::make_shared<KHARMAPackage>("ISMR");
    Params& params = pkg->AllParams();

    // Parameters
    // TODO add "poles" specifically if we ever support other areas
    int nlevels = pin->GetOrAddInteger("ismr", "nlevels", 3);
    params.Add("nlevels", nlevels);
    if (nlevels < 1)
        throw std::runtime_error("Internal SMR requires a positive number of levels!");

    // The "wrap" direction is the direction in which groups of zones are merged:
    // X3 (phi) for spherical coordinates, X2 (azimuth) for cylindrical.
    const std::string base = pin->GetOrAddString("coordinates", "base", "minkowski");
    const bool cylindrical = (base == "cylindrical_minkowski" ||
                              base == "cyl_minkowski" || base == "cylindrical");
    params.Add("cylindrical", cylindrical);
    const int nx_wrap =
        pin->GetInteger("parthenon/meshblock", (cylindrical) ? "nx2" : "nx3");

    // The wrap() function treats the *block interior* as the full periodic wrap.  If
    // the mesh is divided into multiple blocks along the wrap direction, groups would
    // be computed against the wrong neighbors at block seams rather than across the
    // periodic boundary.  Catch that here rather than producing silent garbage.
    const int nx_wrap_mesh =
        pin->GetInteger("parthenon/mesh", (cylindrical) ? "nx2" : "nx3");
    if (nx_wrap != nx_wrap_mesh) {
        throw std::runtime_error(
            "Internal SMR requires the entire wrapped row (phi/azimuth) to fit within "
            "one block in the wrap direction: meshblock nx must equal mesh nx in the "
            "wrap direction.");
    }
    // Likewise the coarse groups must tile the interior exactly, or the
    // "(w - ng) % cell_len == 0" group-start logic misaligns across the wrap seam.
    if (nx_wrap % (1 << nlevels) != 0) {
        throw std::runtime_error(
            "Internal SMR requires the wrap-direction block size to be an exact "
            "multiple of the coarsest group width (2^ismr/nlevels).");
    }

    // ISMR cache: not evolved, immediately copied to fluid state after averaging
    // Must be total size of variable list
    int nvar =
        StateDescriptor::CreateResolvedStateDescriptor(*packages)->GetPackDimension(
            Metadata::WithFluxes);
    std::vector<int> s_avg({nvar});
    auto m = Metadata(
        {Metadata::Real, Metadata::Cell, Metadata::Derived, Metadata::OneCopy}, s_avg);
    pkg->AddField("ismr.vars_avg", m);

    // Incompatible with B_FluxCT due to non-local divB, yell
    if (packages->AllPackages().count("B_FluxCT"))
        throw std::runtime_error(
            "Internal SMR is not compatible with Flux-CT magnetic field transport!");
    // Otherwise declare a face temporary
    if (packages->AllPackages().count("B_CT")) {
        m = Metadata(
            {Metadata::Real, Metadata::Face, Metadata::Derived, Metadata::OneCopy});
        pkg->AddField("ismr.fB_avg", m);
    }

    // Incompatible with 2D simulations in spherical coordinates, where the wrap
    // direction *is* x3.  Cylindrical 2D r/theta runs collapse x3, which is the
    // "other" direction, and are fine.
    if (!cylindrical && pin->GetInteger("parthenon/meshblock", "nx3") == 1)
        throw std::runtime_error(
            "Internal SMR is not compatible with 2D blocks or meshes!");

    // Second-order ISMR replaces the wrap-direction fluxes with effective fluxes
    // over each coarse group. Without it ISMR is only first-order derefinement.
    bool second_order = pin->GetOrAddBoolean("ismr", "second_order", true);
    params.Add("second_order", second_order);
    if (second_order) {
        pkg->FixFlux = ISMR::FixFlux;
    }

    // TODO register a split-operator callback?

    return pkg;
}

namespace ISMR
{
namespace
{
// Which boundary faces get an ISMR band for this coordinate system:
//   spherical   (t, r, theta, phi):  faces normal to X2 at the poles, groups wrap in X3
//   cylindrical (t, r, theta,   z):  face normal to X1 at the axis, groups wrap in X2
inline bool isISMRFace(bool cylindrical, BoundaryFace bface)
{
    auto bdir = KBoundaries::BoundaryDirection(bface);
    auto binner = KBoundaries::BoundaryIsInner(bface);
    if (cylindrical) {
        // Only the axis side is a polar boundary; outer_x1 is an ordinary radial face
        return bdir == X1DIR && binner;
    } else {
        return bdir == X2DIR;
    }
}
} // namespace
} // namespace ISMR

// Exact integer 2^n for n >= 0, and 0 for n < 0 -- matches the old
// floating-point power truncation for negative n while avoiding both
// fp pow (which can truncate 2^n to 2^n - 1 on the int cast)
// and undefined negative shifts.
KOKKOS_FORCEINLINE_FUNCTION
int ipow2(const int n)
{
    return (n >= 0) ? (1 << n) : 0;
}

// Capacity of the per-variable stack temporaries in FixFluxBoundary kernel2.
// FixFluxBoundary throws on host if the WithFluxes cell pack ever exceeds it,
// so a growing pack fails loudly instead of overflowing the arrays.
constexpr int MAX_FLUX_VARS = 32;

TaskStatus ISMR::DerefinePoles(MeshData<Real>* md, std::vector<MetadataFlag> flags)
{
    Flag("ISMR_DerefinePoles");
    auto pmesh = md->GetMeshPointer();
    const int nlevels = pmesh->packages.Get("ISMR")->Param<int>("nlevels");

    // Figure out indices
    int ng = Globals::nghost;
    for (int iblock = 0; iblock < md->NumBlocks(); iblock++) {
        auto& rc = md->GetBlockData(iblock);
        auto pmb = rc->GetBlockPointer();
        const bool cylindrical = pmb->coords.coords.is_cylindrical();
        using FC = Metadata::FlagCollection;
        auto flags_nob = FC(flags) - FC({Metadata::GetUserFlag("B_CT"),
                                            Metadata::GetUserFlag("StartupOnly")},
                                         true);
        auto vars = rc->PackVariables(flags_nob);
        auto vars_avg = rc->PackVariables(std::vector<std::string>{"ismr.vars_avg"});

        const int nvar = vars.GetDim(4);
        for (int i = 0; i < BOUNDARY_NFACES; i++) {
            BoundaryFace bface = (BoundaryFace)i;
            if (!isISMRFace(cylindrical, bface)) continue;
            if (!KBoundaries::IsPhysicalBoundary(pmb, bface)) continue;
            const bool binner = KBoundaries::BoundaryIsInner(bface);

            // indices
            IndexRange3 bCC = KDomain::GetRange(rc, IndexDomain::interior, CC);
            // last physical face
            const int f_f = (binner) ? ((cylindrical) ? bCC.is : bCC.js)
                                     : ((cylindrical) ? bCC.ie + 1 : bCC.je + 1);
            // start of the lowest level of derefinement
            const int f_ps = (binner) ? f_f + (nlevels - 1) : f_f - (nlevels - 1);
            // Range of face-direction indices to be de-refined
            const IndexRange f_p = {(binner) ? f_f : f_ps, (binner) ? f_ps : f_f};

            if (!cylindrical) {
                // TODO the following could be done in 1 kernel w/nested parallelism
                // fluid variables average
                pmb->par_for("DerefinePoles_avg", 0, nvar - 1, bCC.ks, bCC.ke, f_p.s,
                    f_p.e, bCC.is, bCC.ie,
                    KOKKOS_LAMBDA (const int &v, const int &k, const int &j, const int &i)
                    {
                        const int coarse_cell_len =
                            ipow2(((binner) ? f_ps - j : j - f_ps) + 1);
                        // cell center
                        const int j_c = j + ((binner) ? 0 : -1);
                        // this fine cell's k-index within the coarse cell
                        const int k_fine = (k - ng) % coarse_cell_len;
                        // starting k-index of the coarse cell
                        const int k_start = k - k_fine;

                        // average each var over next `coarse_cell_len` cells
                        // Lots of repeated ops but we don't care, this is applied over a
                        // small region
                        Real avg = 0.;
                        for (int ktemp = 0; ktemp < coarse_cell_len; ++ktemp)
                            avg += vars(v, k_start + ktemp, j_c, i);
                        avg /= coarse_cell_len;
                        vars_avg(v, k, j_c, i) = avg;
                    });
                // fluid variables write
                pmb->par_for("DerefinePoles_write", 0, nvar - 1, bCC.ks, bCC.ke, f_p.s,
                    f_p.e, bCC.is, bCC.ie,
                    KOKKOS_LAMBDA (const int &v, const int &k, const int &j, const int &i)
                    {
                        const int j_c = j + ((binner) ? 0 : -1); // cell center
                        vars(v, k, j_c, i) = vars_avg(v, k, j_c, i);
                    });
            } else {
                // Cylindrical: the band is indexed by i near the axis, groups of
                // zones run in the azimuthal j direction.  The axis boundary is
                // always an inner boundary.
                // fluid variables average
                pmb->par_for("DerefinePoles_avg_fluid_cyl", 0, nvar - 1, bCC.ks, bCC.ke,
                    bCC.js, bCC.je, f_p.s, f_p.e,
                    KOKKOS_LAMBDA (const int &v, const int &k, const int &j, const int &i)
                    {
                        const int coarse_cell_len = ipow2((f_ps - i) + 1);
                        // this fine cell's j-index within the coarse cell
                        const int j_fine = (j - ng) % coarse_cell_len;
                        // starting j-index of the coarse cell
                        const int j_start = j - j_fine;

                        Real avg = 0.;
                        for (int jtemp = 0; jtemp < coarse_cell_len; ++jtemp)
                            avg += vars(v, k, j_start + jtemp, i);
                        avg /= coarse_cell_len;
                        vars_avg(v, k, j, i) = avg;
                    });
                // fluid variables write
                pmb->par_for("DerefinePoles_write_fluid_cyl", 0, nvar - 1, bCC.ks, bCC.ke,
                    bCC.js, bCC.je, f_p.s, f_p.e,
                    KOKKOS_LAMBDA (const int &v, const int &k, const int &j, const int &i)
                    {
                        vars(v, k, j, i) = vars_avg(v, k, j, i);
                    });
            }
        }
    }
    EndFlag();
    return TaskStatus::complete;
}

// Define our own MinMod again for prolongation
KOKKOS_FORCEINLINE_FUNCTION
Real GradMinMod(const Real fc, const Real fm, const Real fp, const Real dxm,
    const Real dxp, Real& gxm, Real& gxp)
{
    gxm = (fc - fm) / dxm;
    gxp = (fp - fc) / dxp;
    return 0.5 * (SIGN(gxm) + SIGN(gxp)) * std::min(std::abs(gxm), std::abs(gxp));
}

KOKKOS_FORCEINLINE_FUNCTION
int wrap(const int k, const int interior_len, const int ng)
{
    // Proper modular arithmetic, valid for any offset (the old
    // '+ 10 * interior_len' only worked within 10 wrap lengths and could
    // still yield a negative C++ % result beyond that).
    return ((k - ng) % interior_len + interior_len) % interior_len + ng;
}

namespace ISMR
{
namespace
{
/**
 * Second-order ISMR fluxes for one polar/axis band of one block.
 *
 * Template parameters:
 *   FACE_DIR:  direction normal to the polar boundary (X2DIR spherical, X1DIR cyl)
 *   WRAP_DIR:  direction in which rows wrap and are grouped (X3DIR sph, X2DIR cyl)
 * "OTHER_DIR" is the remaining direction (X1DIR sph: radial; X3DIR cyl: vertical).
 *
 * Inside the kernels, physical loop indices (k, j, i) are aliased to logical
 * (w, f, o) = (wrap, face, other):
 *   spherical:   w = k, f = j, o = i
 *   cylindrical: w = j, f = i, o = k
 * Packs are always indexed in physical order; the per-direction accessors below
 * perform the (o, w, f) -> (k, j, i) mapping at compile time.
 */
template<int FACE_DIR, int WRAP_DIR>
TaskStatus FixFluxBoundary(
    std::shared_ptr<MeshBlockData<Real>>& rc, bool binner, int nlevels)
{
    constexpr int OTHER_DIR = 6 - FACE_DIR - WRAP_DIR;
    static_assert((FACE_DIR == 2 && WRAP_DIR == 3) || (FACE_DIR == 1 && WRAP_DIR == 2),
        "Unknown ISMR face/wrap pairing");

    auto pmb = rc->GetBlockPointer();

    // indices
    IndexRange3 bCC = KDomain::GetRange(rc, IndexDomain::interior, CC);
    // last physical face
    const int f_f = (binner) ? ((FACE_DIR == 2) ? bCC.js : bCC.is)
                             : ((FACE_DIR == 2) ? bCC.je + 1 : bCC.ie + 1);
    // start of the lowest level of derefinement
    const int f_ps = (binner) ? f_f + nlevels : f_f - nlevels;
    // Range of *faces* to be calculated
    const IndexRange f_p = IndexRange{(binner) ? f_f : f_ps, (binner) ? f_ps : f_f};
    // Length of the interior in the wrapping direction
    const int wrap_len = (WRAP_DIR == 3) ? (bCC.ke - bCC.ks + 1) : (bCC.je - bCC.js + 1);
    const int ng = Globals::nghost;

    const Loci loc_face = loc_of(FACE_DIR);
    const Loci loc_wrap = loc_of(WRAP_DIR);

    PackIndexMap prims_map, cons_map;
    // Pack w/B to match indices with the `Flux.X` below.  Must restrict to *cell*
    // variables like get_flux does: with face_ct active, `cons.fB` also carries
    // WithFluxes metadata, and including it inflates nvar beyond the number of
    // components in the Flux.Pl/Ul/... temporaries (OOB writes, stack-array
    // overflow in kernel 2 -- a source of the historical spherical instabilities).
    auto& F =
        rc->PackVariablesAndFluxes({Metadata::WithFluxes, Metadata::Cell}, cons_map);
    // Going to need the primitive vars
    std::vector<MetadataFlag> prims_flags = {
        Metadata::GetUserFlag("Primitive"), Metadata::Cell};
    const auto& P_all = rc->PackVariables(prims_flags, prims_map);
    const VarMap m_u(cons_map, true), m_p(prims_map, false);

    // And a ton of other stuff
    // But we're modifying the live temporaries, and eventually fluxes, here
    const auto& Pl_all = rc->PackVariables(std::vector<std::string>{"Flux.Pl"});
    const auto& Pr_all = rc->PackVariables(std::vector<std::string>{"Flux.Pr"});
    const auto& Ul_all = rc->PackVariables(std::vector<std::string>{"Flux.Ul"});
    const auto& Ur_all = rc->PackVariables(std::vector<std::string>{"Flux.Ur"});
    const auto& Fl_all = rc->PackVariables(std::vector<std::string>{"Flux.Fl"});
    const auto& Fr_all = rc->PackVariables(std::vector<std::string>{"Flux.Fr"});
    // I assume we should update cmax/cmin. Else we should use the old ones, so
    const auto& cmax = rc->PackVariables(std::vector<std::string>{"Flux.cmax"});
    const auto& cmin = rc->PackVariables(std::vector<std::string>{"Flux.cmin"});

    const EMHD::EMHD_parameters& emhd_params = EMHD::GetEMHDParameters(pmb->packages);
    const auto& eos_params = pmb->packages.Get("eos")->AllParams();
    auto eos = eos_params.Get<Microphysics::EOS::EOS>("d.EOS");
    const auto& G = pmb->coords;
    const int nvar = F.GetDim(4);
    if (nvar > MAX_FLUX_VARS)
        throw std::runtime_error(
            "ISMR FixFlux: WithFluxes cell pack larger than stack temporary capacity");

    if (pmb->packages.Get("Globals")->Param<int>("verbose") > 1) {
        std::cout << "[ISMR diag] nvar(F)=" << nvar << " Pl=" << Pl_all.GetDim(4)
                  << " Ul=" << Ul_all.GetDim(4) << " Fl=" << Fl_all.GetDim(4)
                  << " cmax=" << cmax.GetDim(4) << " P=" << P_all.GetDim(4)
                  << " bounds k[" << bCC.ks << "," << bCC.ke << "] j[" << bCC.js << ","
                  << bCC.je << "] i[" << bCC.is << "," << bCC.ie << "]"
                  << " f_p[" << f_p.s << "," << f_p.e << "]"
                  << " Pl kdim[" << Pl_all.GetDim(1) << "," << Pl_all.GetDim(2) << ","
                  << Pl_all.GetDim(3) << "]" << std::endl;
    }

    // Whether fluxes through the innermost face of the band must vanish because that
    // face *is* the polar boundary: spherical pole faces and the cylindrical axis
    // face at r=0 have zero area.  A cylindrical inner boundary at r > 0 is an
    // ordinary radial face with real flux through it, and zeroing it would destroy
    // the near-axis momentum balance; leave those fluxes to the split treatment.
    bool zero_inner_face_flux = (FACE_DIR == 2);
    if (FACE_DIR == 1) {
        zero_inner_face_flux = (m::abs(G.Xf<1>(f_f)) < 1e-8);
    }

    // Kernel 1: wrap-direction ("phi"/azimuth) fluxes across coarse-group boundaries.
    // Cells corresponding to our range of faces end one index earlier!
    auto kernel1 = KOKKOS_LAMBDA(const int& k, const int& j, const int& i)
    {
        const int w = (WRAP_DIR == 3) ? k : j;
        const int f = (FACE_DIR == 2) ? j : i;
        const int o = (OTHER_DIR == 3) ? k : i;

        // Inner cells must match their *outside* fluxes
        const int our_cell_len =
            m::min(ipow2(((binner) ? f_ps - (f + 1) : f - f_ps) + 1), wrap_len);

        // we always run over the interior only, so this is valid
        // TODO reorganize for less for loops
        if ((w - ng) % our_cell_len == 0) {
            const int dir = WRAP_DIR;
            FourVectors Dtmp;
            Real cmaxL, cminL, cmaxR, cminR;

            // Reconstruction for the wrap direction
            const int w_right = wrap(w + our_cell_len, wrap_len, ng);
            const int w_left = wrap(w - our_cell_len, wrap_len, ng);
            const int w_left2 = wrap(w - 2 * our_cell_len, wrap_len, ng);
            auto P = [&](int ip, int ww) -> Real&
            {
                if (WRAP_DIR == 3)
                    return P_all(ip, ww, f, o);
                else
                    return P_all(ip, o, ww, f);
            };
            auto Tmp = [&](auto& pack, int ip, int ww) -> Real&
            {
                if (WRAP_DIR == 3)
                    return pack(ip, ww, f, o);
                else
                    return pack(ip, o, ww, f);
            };
            Real tmp;
            PLOOP {
                KReconstruction::reconstruct<KReconstruction::Type::linear_mc>(0.,
                    P(ip, w_left2), P(ip, w_left), P(ip, w), 0., tmp, Tmp(Pl_all, ip, w));
                KReconstruction::reconstruct<KReconstruction::Type::linear_mc>(0.,
                    P(ip, w_left), P(ip, w), P(ip, w_right), 0., Tmp(Pr_all, ip, w), tmp);
            }

            // Left
            GRMHD::calc_4vecs(G, Pl_all, m_p, k, j, i, loc_wrap, Dtmp);
            Flux::prim_to_flux(G, Pl_all, m_p, Dtmp, emhd_params, eos, k, j, i, 0, Ul_all,
                m_u, loc_wrap);
            Flux::prim_to_flux(G, Pl_all, m_p, Dtmp, emhd_params, eos, k, j, i, dir,
                Fl_all, m_u, loc_wrap);
            // Magnetosonic speeds
            Flux::vchar(G, Pl_all, m_p, Dtmp, eos, emhd_params, k, j, i, loc_wrap, dir,
                cmaxL, cminL);
            // Record speeds
            cmax(dir - 1, k, j, i) = m::max(0., cmaxL);
            cmin(dir - 1, k, j, i) = m::min(0., cminL);

            // Right
            GRMHD::calc_4vecs(G, Pr_all, m_p, k, j, i, loc_wrap, Dtmp);
            Flux::prim_to_flux(G, Pr_all, m_p, Dtmp, emhd_params, eos, k, j, i, 0, Ur_all,
                m_u, loc_wrap);
            Flux::prim_to_flux(G, Pr_all, m_p, Dtmp, emhd_params, eos, k, j, i, dir,
                Fr_all, m_u, loc_wrap);
            // Magnetosonic speeds
            Flux::vchar(G, Pr_all, m_p, Dtmp, eos, emhd_params, k, j, i, loc_wrap, dir,
                cmaxR, cminR);

            // Reset cmax/cmin based on our flux
            cmax(dir - 1, k, j, i) = m::max(cmax(dir - 1, k, j, i), cmaxR);
            cmin(dir - 1, k, j, i) = -m::min(cmin(dir - 1, k, j, i), cminR);

            // Use LLF flux
            PLOOP
                F.flux(WRAP_DIR, ip, k, j, i) = Flux::llf(Fl_all(ip, k, j, i),
                    Fr_all(ip, k, j, i), cmax(dir - 1, k, j, i), cmin(dir - 1, k, j, i),
                    Ul_all(ip, k, j, i), Ur_all(ip, k, j, i));
        }
    };
    if (FACE_DIR == 2) {
        pmb->par_for("ISMR_fluxes_big3", bCC.ks, bCC.ke + 1, f_p.s, f_p.e - 1, bCC.is,
            bCC.ie, kernel1);
    } else {
        pmb->par_for("ISMR_fluxes_big3", bCC.ks, bCC.ke, bCC.js, bCC.je + 1, f_p.s,
            f_p.e - 1, kernel1);
    }

    // Clear the flux temporaries.  Note the +1 extensions are only needed (and
    // only safe) along directions the kernels write faces one past the interior:
    // the wrap direction and the face direction.  In 2D cylindrical runs the
    // collapsed x3 has no ghost padding at all, so clearing ke+1 there writes
    // past the end of the Flux.* temporaries.
    const int cl_k = (WRAP_DIR == 3) ? bCC.ke + 1 : bCC.ke;
    const int cl_j = (WRAP_DIR == 2 || FACE_DIR == 2) ? bCC.je + 1 : bCC.je;
    const int cl_i = (FACE_DIR == 1) ? bCC.ie + 1 : bCC.ie;
    pmb->par_for("ISMR_clearP", 0, nvar - 1, bCC.ks, cl_k, bCC.js, cl_j, bCC.is, cl_i,
        KOKKOS_LAMBDA (const int &v, const int &k, const int &j, const int &i)
        {
            Pl_all(v, k, j, i) = 0.;
            Pr_all(v, k, j, i) = 0.;
            Ul_all(v, k, j, i) = 0.;
            Ur_all(v, k, j, i) = 0.;
            Fl_all(v, k, j, i) = 0.;
            Fr_all(v, k, j, i) = 0.;
        });

    // Kernel 2: face-direction fluxes between band rows.
    // Iterate over faces to replace: from polar face (in case of excision) to outer face
    // of the last refinement row
    auto kernel2 = KOKKOS_LAMBDA(const int& k, const int& j, const int& i)
    {
        const int w = (WRAP_DIR == 3) ? k : j;
        const int f = (FACE_DIR == 2) ? j : i;
        const int o = (OTHER_DIR == 3) ? k : i;

        const int our_cell_len =
            m::min(ipow2(((binner) ? f_ps - f : f - f_ps) + 1), wrap_len);

        // For each cell and its face on the larger/inner side,
        // stopping at the last large cell...
        if ((w - ng) % our_cell_len == 0) {
            // COMMON VALUES

            // These are *cells*.  Correct for sides of the face
            const int f_coarse = (binner) ? f - 2 : f + 1;
            const int f_cell = (binner) ? f - 1 : f;
            const int f_fine = (binner) ? f : f - 1;
            const int f_fine2 = (binner) ? f + 1 : f - 2;

            // RECONSTRUCT FOR LARGE/OUTWARD FLUX
            // Prolongate the row inside us w/minmod
            // TODO does this do anything right in ghosts?
            // IN == COARSE, TOWARD POLE
            // OUT == FINE, TOWARD DOMAIN
            const int coarse_cell_len =
                m::min(ipow2(((binner) ? f_ps - f : f - f_ps) + 2), wrap_len);
            // ALLOW these lengths to be 0, which will result in averaging zones with
            // themselves All loops are taken over max(len, 1) to avoid infinite loops
            const int fine_cell_len =
                m::min(ipow2((binner) ? f_ps - f : f - f_ps), wrap_len);
            const int fine2_cell_len =
                m::min(ipow2(((binner) ? f_ps - f : f - f_ps) - 1), wrap_len);

            auto P = [&](int ip, int ww, int ff) -> Real&
            {
                if (WRAP_DIR == 3)
                    return P_all(ip, ww, ff, o);
                else
                    return P_all(ip, o, ww, ff);
            };

            // RECONSTRUCT LARGE
            PLOOP {
                Real gx3m_coarse, gx3p_coarse;
                Real gx3c_coarse = GradMinMod(P(ip, w, f_coarse),
                    P(ip, wrap(w - coarse_cell_len, wrap_len, ng), f_coarse),
                    P(ip, wrap(w + coarse_cell_len, wrap_len, ng), f_coarse),
                    coarse_cell_len * G.Dxc<WRAP_DIR>(),
                    coarse_cell_len * G.Dxc<WRAP_DIR>(), gx3m_coarse, gx3p_coarse);
                if (1) { // If we're using minmod...
                    gx3m_coarse = gx3c_coarse;
                    gx3p_coarse = gx3c_coarse;
                }

                // Interpolate to left or right half-cell center of large cell,
                // half our length regardless of coarseness
                Real p_coarse = ((w - ng) % coarse_cell_len == 0)
                                    ? P(ip, w, f_coarse) - gx3m_coarse * our_cell_len /
                                                               2.0 * G.Dxc<WRAP_DIR>()
                                    : P(ip, w, f_coarse) + gx3p_coarse * our_cell_len /
                                                               2.0 * G.Dxc<WRAP_DIR>();

                // Restrict the row outside us
                Real p_fine =
                    0.5 * (P(ip, w, f_fine) +
                              P(ip, wrap(w + fine_cell_len, wrap_len, ng), f_fine));

                // Double-restrict the row two outside us
                // Phrased like this to fall back to single-restriction if fine2_cell_len
                // == 0
                Real p_fine2 =
                    0.25 *
                    (P(ip, w, f_fine2) +
                        P(ip, wrap(w + fine2_cell_len, wrap_len, ng), f_fine2) +
                        P(ip, wrap(w + fine_cell_len, wrap_len, ng), f_fine2) +
                        P(ip, wrap(w + fine_cell_len + fine2_cell_len, wrap_len, ng),
                            f_fine2));

                Real tmp;
                // Reconstruct at the *face*, f
                // Rightward reconstructed flux (vs zone center) is on the left side of
                // the zone *face*, so we swap the sense of right & left here when
                // assigning to the face-centered fluxes Pl, Pr
                auto Tmp = [&](auto& pack, int ip) -> Real&
                {
                    if (WRAP_DIR == 3)
                        return pack(ip, w, f, o);
                    else
                        return pack(ip, o, w, f);
                };
                if (binner) {
                    // Inner edge: outward is right
                    KReconstruction::reconstruct<KReconstruction::Type::linear_mc>(
                        0., p_coarse, P(ip, w, f_cell), p_fine, 0., tmp, Tmp(Pl_all, ip));
                    KReconstruction::reconstruct<KReconstruction::Type::linear_mc>(
                        0., P(ip, w, f_cell), p_fine, p_fine2, 0., Tmp(Pr_all, ip), tmp);
                } else {
                    // Outer edge: outward is left
                    KReconstruction::reconstruct<KReconstruction::Type::linear_mc>(
                        0., p_fine2, p_fine, P(ip, w, f_cell), 0., tmp, Tmp(Pl_all, ip));
                    KReconstruction::reconstruct<KReconstruction::Type::linear_mc>(
                        0., p_fine, P(ip, w, f_cell), p_coarse, 0., Tmp(Pr_all, ip), tmp);
                }
            }

            // FLUX LARGE
            // Find the Riemann-solved and corrected flux through face f
            FourVectors Dtmp;
            Real large_flux[MAX_FLUX_VARS];
            Real right_small_flux[MAX_FLUX_VARS];
            Real left_small_flux[MAX_FLUX_VARS];
            {
                // -> calculate the outward flux (LR, Riemann solve)
                // Left
                GRMHD::calc_4vecs(G, Pl_all, m_p, k, j, i, loc_face, Dtmp);
                Flux::prim_to_flux(G, Pl_all, m_p, Dtmp, emhd_params, eos, k, j, i, 0,
                    Ul_all, m_u, loc_face);
                Flux::prim_to_flux(G, Pl_all, m_p, Dtmp, emhd_params, eos, k, j, i,
                    FACE_DIR, Fl_all, m_u, loc_face);
                // Magnetosonic speeds
                Real cmaxL, cminL;
                Flux::vchar(G, Pl_all, m_p, Dtmp, eos, emhd_params, k, j, i, loc_face,
                    FACE_DIR, cmaxL, cminL);
                // Record speeds
                cmax(FACE_DIR - 1, k, j, i) = m::max(0., cmaxL);
                cmin(FACE_DIR - 1, k, j, i) = m::min(0., cminL);

                // Right
                GRMHD::calc_4vecs(G, Pr_all, m_p, k, j, i, loc_face, Dtmp);
                Flux::prim_to_flux(G, Pr_all, m_p, Dtmp, emhd_params, eos, k, j, i, 0,
                    Ur_all, m_u, loc_face);
                Flux::prim_to_flux(G, Pr_all, m_p, Dtmp, emhd_params, eos, k, j, i,
                    FACE_DIR, Fr_all, m_u, loc_face);
                // Magnetosonic speeds
                Real cmaxR, cminR;
                Flux::vchar(G, Pr_all, m_p, Dtmp, eos, emhd_params, k, j, i, loc_face,
                    FACE_DIR, cmaxR, cminR);

                // Reset cmax/cmin based on our flux
                cmax(FACE_DIR - 1, k, j, i) = m::max(cmax(FACE_DIR - 1, k, j, i), cmaxR);
                cmin(FACE_DIR - 1, k, j, i) = -m::min(cmin(FACE_DIR - 1, k, j, i), cminR);

                // Use LLF flux
                PLOOP {
                    large_flux[ip] = Flux::llf(Fl_all(ip, k, j, i), Fr_all(ip, k, j, i),
                        cmax(FACE_DIR - 1, k, j, i), cmin(FACE_DIR - 1, k, j, i),
                        Ul_all(ip, k, j, i), Ur_all(ip, k, j, i));
                }
            }

            // RECONSTRUCT SMALL
            PLOOP {
                // RECONSTRUCT FOR SMALL/INWARD FLUXES (2, one in from each outer cell)
                for (int comp_w = w; comp_w < w + our_cell_len;
                    comp_w += m::max(fine_cell_len, 1)) {
                    Real gx3m_coarse, gx3p_coarse;
                    Real gx3c_coarse = GradMinMod(P(ip, w, f_coarse),
                        P(ip, wrap(w - coarse_cell_len, wrap_len, ng), f_coarse),
                        P(ip, wrap(w + coarse_cell_len, wrap_len, ng), f_coarse),
                        coarse_cell_len * G.Dxc<WRAP_DIR>(),
                        coarse_cell_len * G.Dxc<WRAP_DIR>(), gx3m_coarse, gx3p_coarse);
                    if (1) { // If we're using minmod...
                        gx3m_coarse = gx3c_coarse;
                        gx3p_coarse = gx3c_coarse;
                    }

                    // Interpolate to the correct *quarter-cell* center of large cell,
                    // using the slope we already computed
                    Real p_coarse = ((comp_w - ng) % coarse_cell_len == 0)
                                        ? (((comp_w - ng) % our_cell_len == 0)
                                                  ? P(ip, comp_w, f_coarse) -
                                                        gx3m_coarse * 3 * fine_cell_len /
                                                            2.0 * G.Dxc<WRAP_DIR>()
                                                  : P(ip, comp_w, f_coarse) -
                                                        gx3m_coarse * fine_cell_len /
                                                            2.0 * G.Dxc<WRAP_DIR>())
                                        : (((comp_w - ng) % our_cell_len == 0)
                                                  ? P(ip, comp_w, f_coarse) +
                                                        gx3p_coarse * fine_cell_len /
                                                            2.0 * G.Dxc<WRAP_DIR>()
                                                  : P(ip, comp_w, f_coarse) +
                                                        gx3p_coarse * 3 * fine_cell_len /
                                                            2.0 * G.Dxc<WRAP_DIR>());

                    // Prolongate ourselves
                    Real gx3m, gx3p;
                    Real gx3c = GradMinMod(P(ip, comp_w, f_cell),
                        P(ip, wrap(comp_w - our_cell_len, wrap_len, ng), f_cell),
                        P(ip, wrap(comp_w + our_cell_len, wrap_len, ng), f_cell),
                        our_cell_len * G.Dxc<WRAP_DIR>(),
                        our_cell_len * G.Dxc<WRAP_DIR>(), gx3m, gx3p);
                    if (1) {
                        gx3m = gx3c;
                        gx3p = gx3c;
                    }
                    Real p_ours = ((comp_w - ng) % our_cell_len == 0)
                                      ? P(ip, comp_w, f_cell) -
                                            gx3m * fine_cell_len / 2.0 * G.Dxc<WRAP_DIR>()
                                      : P(ip, comp_w, f_cell) + gx3p * fine_cell_len /
                                                                    2.0 *
                                                                    G.Dxc<WRAP_DIR>();

                    // Leave the next row alone

                    // But restrict the following row
                    Real p_fine2 =
                        0.5 *
                        (P(ip, comp_w, f_fine2) +
                            P(ip, wrap(comp_w + fine2_cell_len, wrap_len, ng), f_fine2));

                    Real tmp;
                    auto TmpC = [&](auto& pack, int ip2, int ww) -> Real&
                    {
                        if (WRAP_DIR == 3)
                            return pack(ip2, ww, f, o);
                        else
                            return pack(ip2, o, ww, f);
                    };
                    if (binner) {
                        // Inner edge: outward is right
                        KReconstruction::reconstruct<KReconstruction::Type::linear_mc>(0.,
                            p_coarse, P(ip, comp_w, f_cell), P(ip, comp_w, f_fine), 0.,
                            tmp, TmpC(Pl_all, ip, comp_w));
                        KReconstruction::reconstruct<KReconstruction::Type::linear_mc>(0.,
                            P(ip, comp_w, f_cell), P(ip, comp_w, f_fine), p_fine2, 0.,
                            TmpC(Pr_all, ip, comp_w), tmp);
                    } else {
                        // Outer edge: outward is left
                        KReconstruction::reconstruct<KReconstruction::Type::linear_mc>(0.,
                            p_fine2, P(ip, comp_w, f_fine), P(ip, comp_w, f_cell), 0.,
                            tmp, TmpC(Pl_all, ip, comp_w));
                        KReconstruction::reconstruct<KReconstruction::Type::linear_mc>(0.,
                            P(ip, comp_w, f_fine), P(ip, comp_w, f_cell), p_coarse, 0.,
                            TmpC(Pr_all, ip, comp_w), tmp);
                    }
                }
            }

            // FLUX SMALL
            {
                // -> calculate the inward fluxes
                for (int comp_w = w; comp_w < w + our_cell_len;
                    comp_w += m::max(fine_cell_len, 1)) {
                    const int kc = (WRAP_DIR == 3) ? comp_w : k;
                    const int jc = (WRAP_DIR == 3) ? j : comp_w;
                    const int ic = i;
                    // Left
                    GRMHD::calc_4vecs(G, Pl_all, m_p, kc, jc, ic, loc_face, Dtmp);
                    Flux::prim_to_flux(G, Pl_all, m_p, Dtmp, emhd_params, eos, kc, jc, ic,
                        0, Ul_all, m_u, loc_face);
                    Flux::prim_to_flux(G, Pl_all, m_p, Dtmp, emhd_params, eos, kc, jc, ic,
                        FACE_DIR, Fl_all, m_u, loc_face);
                    // Magnetosonic speeds
                    Real cmaxL, cminL;
                    Flux::vchar(G, Pl_all, m_p, Dtmp, eos, emhd_params, kc, jc, ic,
                        loc_face, FACE_DIR, cmaxL, cminL);
                    // Record speeds
                    cmax(FACE_DIR - 1, kc, jc, ic) = m::max(0., cmaxL);
                    cmin(FACE_DIR - 1, kc, jc, ic) = m::min(0., cminL);

                    // Right
                    GRMHD::calc_4vecs(G, Pr_all, m_p, kc, jc, ic, loc_face, Dtmp);
                    Flux::prim_to_flux(G, Pr_all, m_p, Dtmp, emhd_params, eos, kc, jc, ic,
                        0, Ur_all, m_u, loc_face);
                    Flux::prim_to_flux(G, Pr_all, m_p, Dtmp, emhd_params, eos, kc, jc, ic,
                        FACE_DIR, Fr_all, m_u, loc_face);
                    // Magnetosonic speeds
                    Real cmaxR, cminR;
                    Flux::vchar(G, Pr_all, m_p, Dtmp, eos, emhd_params, kc, jc, ic,
                        loc_face, FACE_DIR, cmaxR, cminR);

                    // Reset cmax/cmin based on our flux
                    cmax(FACE_DIR - 1, kc, jc, ic) =
                        m::max(cmax(FACE_DIR - 1, kc, jc, ic), cmaxR);
                    cmin(FACE_DIR - 1, kc, jc, ic) =
                        -m::min(cmin(FACE_DIR - 1, kc, jc, ic), cminR);

                    // Use LLF flux
                    PLOOP {
                        if ((comp_w - ng) % our_cell_len == 0) {
                            left_small_flux[ip] = Flux::llf(Fl_all(ip, kc, jc, ic),
                                Fr_all(ip, kc, jc, ic), cmax(FACE_DIR - 1, kc, jc, ic),
                                cmin(FACE_DIR - 1, kc, jc, ic), Ul_all(ip, kc, jc, ic),
                                Ur_all(ip, kc, jc, ic));
                        } else {
                            right_small_flux[ip] = Flux::llf(Fl_all(ip, kc, jc, ic),
                                Fr_all(ip, kc, jc, ic), cmax(FACE_DIR - 1, kc, jc, ic),
                                cmin(FACE_DIR - 1, kc, jc, ic), Ul_all(ip, kc, jc, ic),
                                Ur_all(ip, kc, jc, ic));
                        }
                    }
                }
            }

            // Final flux set
            if (f == f_f && zero_inner_face_flux) {
                PLOOP {
                    // No flux through the polar/axis face itself
                    for (int comp_w = w; comp_w < w + our_cell_len; comp_w++) {
                        if (WRAP_DIR == 3)
                            F.flux(FACE_DIR, ip, comp_w, f, o) = 0.0;
                        else
                            F.flux(FACE_DIR, ip, o, comp_w, f) = 0.0;
                    }
                }
            } else {
                PLOOP {
                    // Flux-correct and split the single resultant flux equally down to
                    // the fine zones.
                    // Special case our_cell_len == 1 (the inner band/fine interface
                    // face): the small-flux loop above then runs only once and sets
                    // only left_small_flux, so blend with it directly instead of
                    // reading uninitialized right_small_flux.  The same single-
                    // iteration case occurs whenever fine_cell_len >= our_cell_len
                    // (all inner-boundary faces, where fine_cell_len == our_cell_len).
                    const Real small_avg =
                        (our_cell_len == 1 || fine_cell_len >= our_cell_len)
                            ? left_small_flux[ip]
                            : 0.5 * (right_small_flux[ip] + left_small_flux[ip]);
                    for (int comp_w = w; comp_w < w + our_cell_len; comp_w++) {
                        if (WRAP_DIR == 3)
                            F.flux(FACE_DIR, ip, comp_w, f, o) =
                                0.5 * (large_flux[ip] + small_avg);
                        else
                            F.flux(FACE_DIR, ip, o, comp_w, f) =
                                0.5 * (large_flux[ip] + small_avg);
                    }
                }
            }
        }
    };
    if (FACE_DIR == 2) {
        pmb->par_for(
            "ISMR_fluxes_2", bCC.ks, bCC.ke, f_p.s, f_p.e, bCC.is, bCC.ie, kernel2);
    } else {
        pmb->par_for(
            "ISMR_fluxes_2", bCC.ks, bCC.ke, bCC.js, bCC.je, f_p.s, f_p.e, kernel2);
    }

    // Kernel 3: internal wrap faces + "other"-direction flux averages for band cells.
    // Cells corresponding to our range of faces end one index earlier!
    auto kernel3 = KOKKOS_LAMBDA(const int& v, const int& k, const int& j, const int& i)
    {
        const int w = (WRAP_DIR == 3) ? k : j;
        const int f = (FACE_DIR == 2) ? j : i;
        const int o = (OTHER_DIR == 3) ? k : i;

        // Inner cells must match their *outside* fluxes
        const int our_cell_len =
            m::min(ipow2(((binner) ? f_ps - (f + 1) : f - f_ps) + 1), wrap_len);

        // we always run over the interior only, so this is valid
        if ((w - ng) % our_cell_len == 0) {
            auto Flux = [&](int dir, int vv, int ww) -> Real&
            {
                if (WRAP_DIR == 3)
                    return F.flux(dir, vv, ww, f, o);
                else
                    return F.flux(dir, vv, o, ww, f);
            };

            // Set the internal faces along the wrap direction by interpolation from
            // the ends.  Very similar to setting internal B via the divergence-zero
            // constraint
            for (int comp_w = w + 1; comp_w < w + our_cell_len; comp_w++) {
                Flux(WRAP_DIR, v, comp_w) =
                    ((comp_w - w) * Flux(WRAP_DIR, v, w + our_cell_len) +
                        (w + our_cell_len - comp_w) * Flux(WRAP_DIR, v, w)) /
                    our_cell_len;
            }

            // Set all faces along the "other" direction to the average of computed
            // fluxes.  These fluxes *should* match pretty closely across a coarse
            // group, since there is no refinement nor bonding in this direction.
            // Skipped when the other direction is collapsed (e.g. 2D cylindrical
            // r/theta runs): those fluxes are never allocated, so touching them
            // trips parthenon's flux-array assertion.
            // TODO could probably get away with setting first flux...
            if (bCC.ke > bCC.ks) {
                Real per_cell_flux = 0.;
                for (int comp_w = w; comp_w < w + our_cell_len; comp_w++)
                    per_cell_flux += Flux(OTHER_DIR, v, comp_w);
                per_cell_flux /= our_cell_len;
                for (int comp_w = w; comp_w < w + our_cell_len; comp_w++)
                    Flux(OTHER_DIR, v, comp_w) = per_cell_flux;
            }
        }
    };
    if (FACE_DIR == 2) {
        pmb->par_for("ISMR_fluxes_13", 0, nvar - 1, bCC.ks, bCC.ke, f_p.s, f_p.e - 1,
            bCC.is, bCC.ie, kernel3);
    } else {
        pmb->par_for("ISMR_fluxes_13", 0, nvar - 1, bCC.ks, bCC.ke, bCC.js, bCC.je, f_p.s,
            f_p.e - 1, kernel3);
    }

    return TaskStatus::complete;
}
} // namespace
} // namespace ISMR

TaskStatus ISMR::FixFlux(MeshData<Real>* md)
{
    Flag("ISMR_FixFlux");
    auto pmesh = md->GetMeshPointer();
    const int nlevels = pmesh->packages.Get("ISMR")->Param<int>("nlevels");

    // We must calculate in each row the "real" fluxes,  with prolongation and
    // restriction at second order, and flux corrections between
    // fine and coarse cells.
    // We must then "emulate" this behavior in the fine cells in order to leave
    // the rest of the kernels alone.

    // Iterate through blocks and select polar (spherical) / axis (cylindrical) faces
    for (int iblock = 0; iblock < md->NumBlocks(); iblock++) {
        auto& rc = md->GetBlockData(iblock);
        auto pmb = rc->GetBlockPointer();
        const bool cylindrical = pmb->coords.coords.is_cylindrical();

        for (int i = 0; i < BOUNDARY_NFACES; i++) {
            BoundaryFace bface = (BoundaryFace)i;
            if (!isISMRFace(cylindrical, bface)) continue;
            if (!KBoundaries::IsPhysicalBoundary(pmb, bface)) continue;
            const bool binner = KBoundaries::BoundaryIsInner(bface);

            if (cylindrical) {
                FixFluxBoundary<X1DIR, X2DIR>(rc, binner, nlevels);
            } else {
                FixFluxBoundary<X2DIR, X3DIR>(rc, binner, nlevels);
            }
        }
    }

    EndFlag();
    return TaskStatus::complete;
}
