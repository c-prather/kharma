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

TEST_CASE("Cylindrical parameters parse and configure CylMinkowskiCoords",
    "[coordinates][cylindrical]")
{
    for (const std::string name :
        {"cylindrical_minkowski", "cyl_minkowski", "cylindrical"}) {
        parthenon::ParameterInput pin;
        pin.SetString("coordinates", "base", name);
        pin.SetString("coordinates", "transform", "null");

        CoordinateEmbedding coords(&pin);

        // Cylindrical is neither spherical nor Cartesian
        REQUIRE_FALSE(coords.is_spherical());
        REQUIRE(coords.is_cylindrical());
        REQUIRE(coords.variant_names() == "CylMinkowskiCoords CylNullTransform");

        // Flat space: no spin, no horizon
        REQUIRE(coords.get_a() == Approx(0.0));
        REQUIRE(coords.get_horizon() == Approx(0.0));

        // The null transform for cylindrical bases bounds only the azimuth;
        // r and z are mesh-set
        REQUIRE(coords.startx(1) == Approx(-1.0));
        REQUIRE(coords.stopx(1) == Approx(-1.0));
        REQUIRE(coords.startx(2) == Approx(0.0));
        REQUIRE(coords.stopx(2) == Approx(2.0 * M_PI));
        REQUIRE(coords.startx(3) == Approx(-1.0));
        REQUIRE(coords.stopx(3) == Approx(-1.0));
    }
}

TEST_CASE("Spherical-only transforms are rejected for a cylindrical base",
    "[coordinates][cylindrical]")
{
    for (const std::string transform : {"modified", "funky", "exponential", "mks"}) {
        parthenon::ParameterInput pin;
        pin.SetString("coordinates", "base", "cylindrical_minkowski");
        pin.SetString("coordinates", "transform", transform);
        // Avoid unrelated required-parameter errors for transforms that read them
        pin.SetReal("coordinates", "hslope", 0.3);
        pin.SetReal("coordinates", "mks_smooth", 0.5);
        pin.SetReal("coordinates", "poly_xt", 0.825);
        pin.SetReal("coordinates", "poly_alpha", 14.0);
        pin.SetString("coordinates", "fmks_type", "nonsmooth");
        pin.SetReal("coordinates", "fmks_zero_point", 0.0);
        REQUIRE_THROWS_AS(CoordinateEmbedding(&pin), std::invalid_argument);
    }
}

TEST_CASE("CylMinkowskiCoords metric is diag(-1, 1, r^2, 1) with sqrt|g| = r",
    "[coordinates][cylindrical]")
{
    CylMinkowskiCoords cyl;

    for (GReal r : {0.001, 0.13, 1.0, 2.7, 6.2831853}) {
        for (GReal th : {-4.9, -1.1, 0.0, 2.3}) {
            for (GReal z : {-2.5, 0.0, 3.9}) {
                GReal X[GR_DIM] = {0., r, th, z};
                Real gcov[GR_DIM][GR_DIM], gcon[GR_DIM][GR_DIM];
                cyl.gcov_embed(X, gcov);

                const Real expected_cov[GR_DIM][GR_DIM] = {{-1., 0., 0., 0.},
                    {0., 1., 0., 0.}, {0., 0., r * r, 0.}, {0., 0., 0., 1.}};
                for (int mu = 0; mu < GR_DIM; mu++)
                    for (int nu = 0; nu < GR_DIM; nu++) {
                        INFO("r=" << r << " th=" << th << " z=" << z << " gcov(" << mu
                                  << "," << nu << ")");
                        REQUIRE(
                            gcov[mu][nu] == Approx(expected_cov[mu][nu]).epsilon(1e-12));
                    }

                // Determinant identity: det(g) = -r^2, so sqrt(|g|) = r
                const GReal det = invert(&gcov[0][0], &gcon[0][0]);
                REQUIRE(std::abs(det + r * r) < 1e-9 * std::max(1.0, r * r));

                const Real expected_con[GR_DIM][GR_DIM] = {{-1., 0., 0., 0.},
                    {0., 1., 0., 0.}, {0., 0., 1. / (r * r), 0.}, {0., 0., 0., 1.}};
                for (int mu = 0; mu < GR_DIM; mu++)
                    for (int nu = 0; nu < GR_DIM; nu++) {
                        INFO("r=" << r << " gcon(" << mu << "," << nu << ")");
                        REQUIRE(gcon[mu][nu] ==
                                Approx(expected_con[mu][nu])
                                    .margin(1e-9 * std::max(1.0, 1. / (r * r))));
                    }
            }
        }
    }

    // The axis r=0 must not produce a singular (non-invertible) metric
    GReal Xaxis[GR_DIM] = {0., 0., 1.2, 0.5};
    Real gcov[GR_DIM][GR_DIM], gcon[GR_DIM][GR_DIM];
    cyl.gcov_embed(Xaxis, gcov);
    const GReal det = invert(&gcov[0][0], &gcon[0][0]);
    REQUIRE(std::isfinite(det));
    // Floored but non-degenerate, same sign as everywhere else
    REQUIRE(det < 0.0);
}

TEST_CASE("Cylindrical coordinate conversion helpers agree with Cartesian values",
    "[coordinates][cylindrical]")
{
    parthenon::ParameterInput pin;
    pin.SetString("coordinates", "base", "cylindrical_minkowski");
    pin.SetString("coordinates", "transform", "null");
    CoordinateEmbedding coords(&pin);

    for (GReal r : {0.05, 1.0, 4.2}) {
        for (GReal az : {-3.0, -0.7, 0.0, 1.9, 5.1}) {
            for (GReal z : {-3.3, 0.0, 2.4}) {
                GReal X[GR_DIM] = {0., r, az, z};

                const GReal x_ref = r * std::cos(az);
                const GReal y_ref = r * std::sin(az);
                const GReal R_ref = std::sqrt(r * r + z * z);
                const GReal th_ref = std::atan2(r, z);

                INFO("r=" << r << " az=" << az << " z=" << z);
                REQUIRE(coords.x_of(X) == Approx(x_ref).margin(1e-12));
                REQUIRE(coords.y_of(X) == Approx(y_ref).margin(1e-12));
                REQUIRE(coords.z_of(X) == Approx(z).margin(1e-12));
                REQUIRE(coords.r_of(X) == Approx(R_ref).margin(1e-12));
                REQUIRE(coords.th_of(X) == Approx(th_ref).margin(1e-12));
                REQUIRE(coords.phi_of(X) == Approx(az));

                // Round-trip: Cartesian radius/azimuth reconstructed from the
                // spherical-style conversions must recover (r, az, z)
                const GReal x = coords.x_of(X), y = coords.y_of(X), zz = coords.z_of(X);
                REQUIRE(std::sqrt(x * x + y * y) == Approx(r).margin(1e-12));
                REQUIRE(zz == Approx(z).margin(1e-12));
            }
        }
    }
}
