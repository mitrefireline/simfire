// Generates crates/simfire-core/tests/data/spot_reference.csv using the USFS behave library:
// maximum flat-terrain spotting distance from a surface fire and firebrand ignition
// probability. Build like oracle.cpp (see README.md).
//
// With the argument `terrain` it instead generates
// crates/simfire-core/tests/data/spot_terrain_reference.csv: flat and mountainous-terrain
// (ridge/valley) maximum spotting distances from surface fires, active crown fires and
// torching trees.
#include <cstdio>
#include <cstring>
#include "spot.h"
#include "ignite.h"

static const SpotFireLocation::SpotFireLocationEnum LOCATIONS[] = {
    SpotFireLocation::MIDSLOPE_WINDWARD, SpotFireLocation::VALLEY_BOTTOM,
    SpotFireLocation::MIDSLOPE_LEEWARD, SpotFireLocation::RIDGE_TOP};

static void setTerrain(Spot& spot, int loc, double rvd, double rve) {
    spot.setDownwindCanopyMode(SpotDownWindCanopyMode::CLOSED);
    spot.setLocation(LOCATIONS[loc]);
    spot.setRidgeToValleyDistance(rvd, LengthUnits::Meters);
    spot.setRidgeToValleyElevation(rve, LengthUnits::Meters);
}

// Columns: kind, location (behave enum value), ridge-to-valley distance m, ridge-to-valley
// elevation m, p1..p6 (kind-specific inputs, SI), flat distance m, mountain distance m.
static int terrain() {
    printf("kind,location,rv_distance,rv_elevation,p1,p2,p3,p4,p5,p6,flat,mountain\n");
    const double rvds[] = {0.0, 200.0, 800.0, 1600.0, 4000.0};
    const double rves[] = {0.0, 50.0, 200.0, 500.0, 1000.0};
    // surface: p1 = flame length m, p2 = 20-ft wind m/s, p3 = downwind cover height m
    const double flames[] = {1.0, 4.0, 10.0};
    const double winds[] = {3.0, 10.0, 20.0};
    const double covers[] = {0.0, 10.0};
    for (int loc = 0; loc < 4; loc++) for (double rvd : rvds) for (double rve : rves)
    for (double fl : flames) for (double w : winds) for (double c : covers) {
        Spot spot;
        setTerrain(spot, loc, rvd, rve);
        spot.setDownwindCoverHeight(c, LengthUnits::Meters);
        spot.setFlameLength(fl, LengthUnits::Meters);
        spot.setWindSpeedAtTwentyFeet(w, SpeedUnits::MetersPerSecond);
        spot.calculateSpottingDistanceFromSurfaceFire();
        printf("surface,%d,%g,%g,%g,%g,%g,0,0,0,%.6f,%.6f\n", loc, rvd, rve, fl, w, c,
               spot.getMaxFlatTerrainSpottingDistanceFromSurfaceFire(LengthUnits::Meters),
               spot.getMaxMountainousTerrainSpottingDistanceFromSurfaceFire(LengthUnits::Meters));
    }
    // crown: p1 = canopy height m, p2 = 20-ft wind m/s, p3 = crown fireline intensity kW/m.
    // behave has no flat-distance getter for crown fires: flat is the mountain distance
    // with no relief.
    const double crvds[] = {500.0, 1600.0, 4000.0};
    const double crves[] = {100.0, 500.0};
    const double heights[] = {15.0, 30.0};
    const double cwinds[] = {8.0, 20.0};
    const double ints[] = {10000.0, 50000.0};
    for (int loc = 0; loc < 4; loc++) for (double rvd : crvds) for (double rve : crves)
    for (double ht : heights) for (double w : cwinds) for (double fi : ints) {
        double out[2];
        for (int k = 0; k < 2; k++) {
            Spot spot;
            setTerrain(spot, loc, k ? rvd : 0.0, k ? rve : 0.0);
            spot.setTreeHeight(ht, LengthUnits::Meters);
            spot.setFirelineIntensity(fi, FirelineIntensityUnits::KilowattsPerMeter);
            spot.setWindSpeedAtTwentyFeet(w, SpeedUnits::MetersPerSecond);
            spot.calculateSpottingDistanceFromActiveCrown();
            out[k] = spot.getMaxMountainousTerrainSpottingDistanceFromActiveCrown(LengthUnits::Meters);
        }
        printf("crown,%d,%g,%g,%g,%g,%g,0,0,0,%.6f,%.6f\n", loc, rvd, rve, ht, w, fi, out[0], out[1]);
    }
    // torch: p1 = species (behave enum value), p2 = DBH m, p3 = tree height m,
    // p4 = number of torching trees, p5 = 20-ft wind m/s, p6 = downwind cover height m.
    // The terrain cycles through locations and a few ridge/valley shapes.
    const double dbhs[] = {0.1, 0.3, 0.6, 1.0};
    const double theights[] = {5.0, 20.0, 40.0};
    const int trees[] = {1, 5, 30};
    const double twinds[] = {0.0, 5.0, 15.0};
    const double tcovers[] = {0.0, 15.0};
    const double trvds[] = {0.0, 800.0, 1600.0};
    const double trves[] = {0.0, 200.0, 500.0};
    int n = 0;
    for (int sp = 0; sp < 14; sp++) for (double dbh : dbhs) for (double th : theights)
    for (int nt : trees) for (double w : twinds) for (double c : tcovers) {
        int loc = n % 4;
        double rvd = trvds[(n / 4) % 3];
        double rve = trves[(n / 12) % 3];
        n++;
        Spot spot;
        setTerrain(spot, loc, rvd, rve);
        spot.setTreeSpecies((SpotTreeSpecies::SpotTreeSpeciesEnum)sp);
        spot.setDBH(dbh, LengthUnits::Meters);
        spot.setTreeHeight(th, LengthUnits::Meters);
        spot.setTorchingTrees(nt);
        spot.setWindSpeedAtTwentyFeet(w, SpeedUnits::MetersPerSecond);
        spot.setDownwindCoverHeight(c, LengthUnits::Meters);
        spot.calculateSpottingDistanceFromTorchingTrees();
        printf("torch,%d,%g,%g,%d,%g,%g,%d,%g,%g,%.6f,%.6f\n", loc, rvd, rve, sp, dbh, th, nt, w, c,
               spot.getMaxFlatTerrainSpottingDistanceFromTorchingTrees(LengthUnits::Meters),
               spot.getMaxMountainousTerrainSpottingDistanceFromTorchingTrees(LengthUnits::Meters));
    }
    return 0;
}

int main(int argc, char** argv) {
    if (argc > 1 && strcmp(argv[1], "terrain") == 0) {
        return terrain();
    }
    printf("kind,a,b,c,value\n");
    // a = flame length m, b = 20-ft wind m/s, c = downwind cover height m -> distance m
    const double flames[] = {0.3, 1.0, 2.0, 4.0, 8.0, 15.0};
    const double winds[] = {0.0, 2.0, 5.0, 10.0, 15.0, 25.0};
    const double covers[] = {0.0, 1.0, 5.0, 15.0, 30.0};
    for (double fl : flames) for (double w : winds) for (double c : covers) {
        Spot spot;
        spot.setDownwindCanopyMode(SpotDownWindCanopyMode::CLOSED);
        spot.setDownwindCoverHeight(c, LengthUnits::Meters);
        spot.setFlameLength(fl, LengthUnits::Meters);
        spot.setWindSpeedAtTwentyFeet(w, SpeedUnits::MetersPerSecond);
        spot.setLocation(SpotFireLocation::RIDGE_TOP);
        spot.setRidgeToValleyDistance(0, LengthUnits::Meters);
        spot.setRidgeToValleyElevation(0, LengthUnits::Meters);
        spot.calculateSpottingDistanceFromSurfaceFire();
        printf("spot,%g,%g,%g,%.6f\n", fl, w, c,
               spot.getMaxFlatTerrainSpottingDistanceFromSurfaceFire(LengthUnits::Meters));
    }
    // a = canopy height m, b = 20-ft wind m/s, c = crown fireline intensity kW/m -> distance m
    const double heights[] = {5.0, 15.0, 30.0};
    const double cwinds[] = {0.0, 3.0, 8.0, 15.0, 25.0};
    const double ints[] = {500.0, 2000.0, 10000.0, 40000.0, 100000.0};
    for (double ht : heights) for (double w : cwinds) for (double fi : ints) {
        Spot spot;
        spot.setDownwindCanopyMode(SpotDownWindCanopyMode::CLOSED);
        spot.setTreeHeight(ht, LengthUnits::Meters);
        spot.setFirelineIntensity(fi, FirelineIntensityUnits::KilowattsPerMeter);
        spot.setWindSpeedAtTwentyFeet(w, SpeedUnits::MetersPerSecond);
        spot.setLocation(SpotFireLocation::RIDGE_TOP);
        spot.setRidgeToValleyDistance(0, LengthUnits::Meters);
        spot.setRidgeToValleyElevation(0, LengthUnits::Meters);
        spot.calculateSpottingDistanceFromActiveCrown();
        printf("crown,%g,%g,%g,%.6f\n", ht, w, fi,
               spot.getMaxMountainousTerrainSpottingDistanceFromActiveCrown(LengthUnits::Meters));
    }
    // a = air temperature C, b = sun shade fraction, c = 1-h moisture fraction -> probability
    const double temps[] = {0.0, 15.0, 25.0, 35.0, 45.0};
    const double shades[] = {0.0, 0.5, 1.0};
    const double moists[] = {0.02, 0.03, 0.05, 0.08, 0.12, 0.20, 0.35};
    for (double t : temps) for (double s : shades) for (double m : moists) {
        Ignite ig;
        ig.setAirTemperature(t, TemperatureUnits::Celsius);
        ig.setSunShade(s, FractionUnits::Fraction);
        ig.setMoistureOneHour(m, FractionUnits::Fraction);
        ig.setMoistureHundredHour(m, FractionUnits::Fraction);
        printf("ignite,%g,%g,%g,%.8f\n", t, s, m,
               ig.calculateFirebrandIgnitionProbability(FractionUnits::Fraction));
    }
}
