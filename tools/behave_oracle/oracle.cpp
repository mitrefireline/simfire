// Generates crates/simfire-core/tests/data/behave_reference.csv using the USFS behave library:
// surface fire runs with Rothermel's wind limit off (as BehavePlus) and on.
// Build (see tools/behave_oracle/README.md):
//   c++ -std=c++17 -O2 -I$BEHAVE/src/behave oracle.cpp $BEHAVE/src/behave/*.cpp -o oracle
#include <cstdio>
#include "behaveRun.h"

int main() {
    FuelModels fuelModels;
    SpeciesMasterTable species;
    BehaveRun run(fuelModels, species);
    const int models[] = {1,2,3,4,5,6,7,8,9,10,11,12,13,
        101,102,103,104,105,106,107,108,109,121,122,123,124,141,142,143,144,145,146,147,148,149,
        161,162,163,164,165,181,182,183,184,185,186,187,188,189,201,202,203,204};
    const double moist[4][5] = {{0.03,0.04,0.05,0.30,0.60},{0.06,0.07,0.08,0.60,0.90},
                                {0.09,0.10,0.11,0.90,1.20},{0.12,0.13,0.14,1.20,1.50}};
    const double winds[] = {0, 5, 15, 30};           // 20-ft wind, mph
    // With Rothermel's wind limit on (SimConfig::wind_limit), stronger winds too, so the cap
    // (effective wind <= 0.9 x reaction intensity) binds across most fuel models.
    const double limit_winds[] = {5, 15, 30, 45, 60};
    const double slopes[] = {0, 20, 60};             // percent
    const double dirs[] = {0, 90, 180};              // wind heading relative to upslope, deg
    const double canopy[2][2] = {{0, 0}, {0.6, 60}}; // cover fraction, height ft
    printf("fuel,moisture,wind_mph,slope_pct,wind_dir,canopy_cover,canopy_height_ft,ros_ftpm,heading_deg,lw,flame_ft,wind_limit,limit_exceeded\n");
    auto one = [&](int fm, int mi, double w, double s, double d, const double* c, bool limit) {
        run.surface.updateSurfaceInputs(fm, moist[mi][0], moist[mi][1], moist[mi][2], moist[mi][3], moist[mi][4],
            FractionUnits::Fraction, w, SpeedUnits::MilesPerHour, WindHeightInputMode::TwentyFoot, d,
            WindAndSpreadOrientationMode::RelativeToUpslope, s, SlopeUnits::Percent, 0,
            c[0], FractionUnits::Fraction, c[1], LengthUnits::Feet, 0.5, FractionUnits::Fraction);
        run.surface.setWindAdjustmentFactorCalculationMethod(WindAdjustmentFactorCalculationMethod::DontUseCrownRatio);
        run.surface.setIsWindLimitEnabled(limit);
        run.surface.doSurfaceRunInDirectionOfMaxSpread();
        printf("%d,%d,%g,%g,%g,%g,%g,%.6f,%.4f,%.6f,%.6f,%d,%d\n", fm, mi, w, s, d, c[0], c[1],
            run.surface.getSpreadRate(SpeedUnits::FeetPerMinute), run.surface.getDirectionOfMaxSpread(),
            run.surface.getFireLengthToWidthRatio(), run.surface.getFlameLength(LengthUnits::Feet),
            limit ? 1 : 0, run.surface.getIsWindLimitExceeded() ? 1 : 0);
    };
    // Limit off (BehavePlus default): 12,720 cases.
    for (int fm : models) for (int mi = 0; mi < 4; mi++) for (double w : winds)
    for (double s : slopes) for (double d : dirs) for (auto& c : canopy) {
        if (w == 0 && d != 0) continue;
        one(fm, mi, w, s, d, c, false);
    }
    // Limit on: 19,080 cases.
    for (int fm : models) for (int mi = 0; mi < 4; mi++) for (double w : limit_winds)
    for (double s : slopes) for (double d : dirs) for (auto& c : canopy) {
        one(fm, mi, w, s, d, c, true);
    }
}
