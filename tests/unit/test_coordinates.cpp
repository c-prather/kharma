/*
 *  File: test_coordinates.cpp
 *
 *  Tests for the CartesianKerrSchild base coordinate system (CartKSCoords).
 *
 *  The metric implemented in CartKSCoords must agree with the well-tested
 *  SphKSCoords metric under the analytic Cartesian-KS <-> spherical-KS map
 *  (see e.g. https://en.wikipedia.org/wiki/Kerr_metric, "Kerr-Schild
 *  coordinates"), which is the same convention implemented in AthenaK's
 *  src/coordinates/cartesian_ks.hpp.
 */

#include <array>
#include <cmath>

#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include <parameter_input.hpp>

#include "coordinate_embedding.hpp"
#include "coordinate_systems.hpp"

using Catch::Approx;

// Solve x^2 + y^2 + z^2 = r^2 + a^2 - a^2 z^2/r^2 for r, independently of
// CartKSCoords::r_ks to cross-check it below
static GReal r_ks_reference(GReal x, GReal y, GReal z, GReal a)
{
    const GReal sigma = x * x + y * y + z * z;
    const GReal a2 = a * a;
    const GReal r2 =
        0.5 * (sigma - a2 + std::sqrt((sigma - a2) * (sigma - a2) + 4.0 * a2 * z * z));
    return std::sqrt(r2);
}

TEST_CASE("CartKSCoords agrees with SphKSCoords under the KS coordinate map",
    "[coordinates][cartesian_ks]")
{
    constexpr Real TOL = 1.e-10;

    for (const GReal a : {0.0, 0.5, 0.9}) {
        CartKSCoords cart_ks(a);
        SphKSCoords sph_ks(a);

        // Sample points with 1.5 <= r_ks <= 12, i.e. safely outside the oblate
        // spheroid |z| = r circumscribing the ring singularity, where
        // theta = arccos(z/r) is real and smooth.
        for (int ix = -3; ix <= 3; ix++) {
            for (int iy = -3; iy <= 3; iy++) {
                for (int iz = -2; iz <= 2; iz++) {
                    // Avoid the phi coordinate singularity x = y = 0
                    if (ix == 0 && iy == 0) continue;
                    GReal x = 1.3 * ix + 0.37, y = 1.1 * iy + 0.53, z = 1.7 * iz + 0.71;

                    GReal Xc[GR_DIM] = {0., x, y, z};
                    const GReal r = r_ks_reference(x, y, z, a);
                    if (r < 1.5 || r > 12.0) continue;
                    const GReal sigma = x * x + y * y + z * z;
                    const GReal a2 = a * a;
                    // Kerr's oblate map: x + iy = (r + ia) e^{i ph} sin(th), z = r
                    // cos(th)
                    const GReal sth = m::sqrt(r * r - z * z) / r;
                    if (sth < 1e-3) // near the polar axis; the map degenerates there
                        continue;
                    const GReal th = std::acos(z / r);
                    const GReal ph = std::atan2(y, x) - std::atan2(a, r);
                    GReal Xs[GR_DIM] = {0., r, th, ph};

                    // Jacobian J[mu][nu] = dXs^mu / dXc^nu
                    const GReal qa = 2.0 * r * r - sigma + a2;
                    const GReal qb = r * r + a2;
                    Real J[GR_DIM][GR_DIM];
                    for (int mu = 0; mu < GR_DIM; mu++)
                        for (int nu = 0; nu < GR_DIM; nu++) J[mu][nu] = 0.;
                    J[0][0] = 1.;
                    J[1][1] = r * x / qa;
                    J[1][2] = r * y / qa;
                    J[1][3] = z * qb / (r * qa);
                    J[2][1] = z * x / (qa * r * sth);
                    J[2][2] = z * y / (qa * r * sth);
                    J[2][3] = -(1. / r - z * z * qb / (r * r * r * qa)) / sth;
                    J[3][1] = -y / (x * x + y * y) + a * x * r / (qa * qb);
                    J[3][2] = x / (x * x + y * y) + a * y * r / (qa * qb);
                    J[3][3] = a * z / (r * qa);

                    // Pull the spherical-KS metric back to Cartesian-KS:
                    // g_c(m,n) = J^a_m J^b_n g_s(a,b)
                    Real gcart_expected[GR_DIM][GR_DIM];
                    Real gcov_sph[GR_DIM][GR_DIM];
                    sph_ks.gcov_embed(Xs, gcov_sph);
                    for (int mu = 0; mu < GR_DIM; mu++)
                        for (int nu = 0; nu < GR_DIM; nu++) {
                            gcart_expected[mu][nu] = 0.;
                            for (int al = 0; al < GR_DIM; al++)
                                for (int be = 0; be < GR_DIM; be++)
                                    gcart_expected[mu][nu] +=
                                        J[al][mu] * J[be][nu] * gcov_sph[al][be];
                        }

                    Real gcart[GR_DIM][GR_DIM];
                    cart_ks.gcov_embed(Xc, gcart);

                    // Catch2's approx is per-comparison; scale tolerance by component
                    for (int mu = 0; mu < GR_DIM; mu++)
                        for (int nu = 0; nu < GR_DIM; nu++) {
                            const Real scale =
                                std::max(1.0, std::abs(gcart_expected[mu][nu]));
                            INFO("spin a=" << a << " at (x,y,z)=(" << x << "," << y << ","
                                           << z << ") component (" << mu << "," << nu
                                           << ")");
                            REQUIRE(std::abs(gcart[mu][nu] - gcart_expected[mu][nu]) <
                                    TOL * scale);
                        }
                }
            }
        }
    }
}

TEST_CASE("CartKSCoords r_ks inverts the Cartesian-KS map", "[coordinates][cartesian_ks]")
{
    for (const GReal a : {0.0, 0.5, 0.9}) {
        CartKSCoords cart_ks(a);
        // r_ks must satisfy r^2 + a^2 - a^2 z^2/r^2 = x^2+y^2+z^2
        for (GReal x : {-3.3, -0.7, 0.2, 1.4, 4.1}) {
            for (GReal y : {-2.2, 0.9, 3.0}) {
                for (GReal z : {-4.5, -0.1, 0.0, 2.6}) {
                    if (x == 0. && y == 0. && z == 0.) continue;
                    GReal X[GR_DIM] = {0., x, y, z};
                    const GReal r = cart_ks.r_ks(X);
                    const GReal lhs = r * r + a * a - a * a * z * z / (r * r);
                    const GReal rhs = x * x + y * y + z * z;
                    INFO("a=" << a << " at (" << x << "," << y << "," << z << ")");
                    REQUIRE(lhs == Approx(rhs).epsilon(1e-12).scale(1.0));
                }
            }
        }
    }
}

TEST_CASE("CartKSCoords metric has unit determinant and KS-form inverse",
    "[coordinates][cartesian_ks]")
{
    // In Cartesian KS coordinates det(g) = det(eta) = -1 since l is null:
    // sqrt(|g|) = 1 everywhere.
    // Also g^mu nu = eta^mu nu + f l^mu l^nu with l^mu = eta^mu nu l_nu.
    for (const GReal a : {0.0, 0.9}) {
        CartKSCoords cart_ks(a);
        for (GReal x : {-4.2, -1.0, 0.6, 3.3}) {
            for (GReal y : {-2.7, 0.0, 1.9}) {
                for (GReal z : {-3.1, -0.4, 0.0, 5.5}) {
                    GReal X[GR_DIM] = {0., x, y, z};
                    // Skip points on the r=0 disk inside the ring, where the chart
                    // (and our soft floor) makes the exact identities inapplicable
                    if (cart_ks.r_ks(X) < 1e-7) continue;
                    Real gcov[GR_DIM][GR_DIM], gcon[GR_DIM][GR_DIM];
                    cart_ks.gcov_embed(X, gcov);
                    const GReal det = invert(&gcov[0][0], &gcon[0][0]);
                    INFO("a=" << a << " at (" << x << "," << y << "," << z
                              << ") determinant");
                    REQUIRE(std::abs(std::sqrt(std::abs(det)) - 1.0) < 1e-9);

                    // Analytic KS-form inverse
                    const GReal r = cart_ks.r_ks(X);
                    const GReal r2 = r * r, a2 = a * a;
                    const GReal qb = r2 + a2;
                    const GReal l_d[GR_DIM] = {
                        1., (r * x + a * y) / qb, (r * y - a * x) / qb, z / r};
                    const GReal l_u[GR_DIM] = {
                        -l_d[0], l_d[1], l_d[2], l_d[3]}; // raise with eta
                    const GReal f = 2.0 * r2 * r / (r2 * r2 + a2 * z * z);
                    for (int mu = 0; mu < GR_DIM; mu++)
                        for (int nu = 0; nu < GR_DIM; nu++) {
                            const GReal eta_inv = (mu == nu) - 2 * (mu == 0 && nu == 0);
                            // Sherman-Morrison with l null: g^ = eta^ - f l^ (x) l^
                            const GReal gcon_ks = eta_inv - f * l_u[mu] * l_u[nu];
                            INFO("a=" << a << " at (" << x << "," << y << "," << z
                                      << ") gcon(" << mu << "," << nu << ")");
                            REQUIRE(std::abs(gcon[mu][nu] - gcon_ks) <
                                    1e-9 * std::max(1.0, std::abs(gcon_ks)));
                        }
                }
            }
        }
    }
}

TEST_CASE("coordinate_ks parameters parse and configure CartKSCoords",
    "[coordinates][cartesian_ks]")
{
    for (const std::string name : {"cartesian_ks", "cart_ks"}) {
        parthenon::ParameterInput pin;
        pin.SetString("coordinates", "base", name);
        pin.SetReal("coordinates", "a", 0.9);

        CoordinateEmbedding coords(&pin);

        REQUIRE_FALSE(coords.is_spherical());
        REQUIRE(coords.get_a() == Approx(0.9));
        // Kerr horizon is a property of the spacetime, not the coordinates
        REQUIRE(coords.get_horizon() == Approx(1.0 + std::sqrt(1.0 - 0.81)));
        REQUIRE(coords.variant_names() == "CartKSCoords NullTransform");

        // Spherical-only transforms must be rejected for a Cartesian base
        pin.SetString("coordinates", "transform", "modified");
        REQUIRE_THROWS_AS(CoordinateEmbedding(&pin), std::invalid_argument);
    }
}
