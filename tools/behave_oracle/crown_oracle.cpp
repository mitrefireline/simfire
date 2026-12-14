// Generates crates/simfire-core/tests/data/crown_reference.csv using the USFS behave library:
// Scott & Reinhardt (2001) crown fire behavior for the head fire. Build like oracle.cpp.
#include <cstdio>
#include "behaveRun.h"

int main() {
    FuelModels fuelModels;
    SpeciesMasterTable species;
    BehaveRun run(fuelModels, species);
    const int models[] = {2, 8, 9, 10, 102, 122, 145, 147, 161, 165, 183, 188};
    // Dead 1-h, 10-h, 100-h, live herbaceous, live woody (fractions). The last two are wet:
    // past fuel model 10's 25% extinction moisture (the crown fuel can't burn) while models
    // with a higher extinction moisture still burn on the surface, and past every model's.
    const double moist[5][5] = {{0.03,0.04,0.05,0.30,0.60},{0.06,0.07,0.08,0.60,0.90},
                                {0.12,0.13,0.14,1.20,1.50},{0.28,0.29,0.30,1.20,1.50},
                                {0.40,0.41,0.42,2.00,2.00}};
    const double winds[] = {0, 10, 25, 40};          // 20-ft wind, mph
    const double slopes[] = {0, 40};                 // percent
    const double dirs[] = {0, 90};                   // wind relative to upslope, deg
    // canopy: cover fraction, height m, base height m, bulk density kg/m3, foliar moisture %
    const double canopy[4][5] = {{0.5, 15, 1.0, 0.10, 100}, {0.7, 25, 3.0, 0.20, 90},
                                 {0.6, 20, 6.0, 0.05, 120}, {0.4, 10, 0.5, 0.30, 80}};
    printf("fuel,moisture,wind_mph,slope_pct,wind_dir,cover,height_m,cbh_m,cbd,fmc,"
           "fire_type,crown_ros_ftpm,cfb,final_ros_ftpm,final_flame_ft,crown_lw\n");
    for (int fm : models) for (int mi = 0; mi < 5; mi++) for (double w : winds)
    for (double s : slopes) for (double d : dirs) for (auto& c : canopy) {
        if (w == 0 && d != 0) continue;
        run.crown.updateCrownInputs(fm, moist[mi][0], moist[mi][1], moist[mi][2], moist[mi][3],
            moist[mi][4], c[4] / 100.0, FractionUnits::Fraction, w, SpeedUnits::MilesPerHour,
            WindHeightInputMode::TwentyFoot, d, WindAndSpreadOrientationMode::RelativeToUpslope, s,
            SlopeUnits::Percent, 0, c[0], FractionUnits::Fraction, c[1], c[2], LengthUnits::Meters,
            0.5, FractionUnits::Fraction, c[3], DensityUnits::KilogramsPerCubicMeter);
        run.crown.setWindAdjustmentFactorCalculationMethod(
            WindAdjustmentFactorCalculationMethod::DontUseCrownRatio);
        run.crown.doCrownRunScottAndReinhardt();
        printf("%d,%d,%g,%g,%g,%g,%g,%g,%g,%g,%d,%.6f,%.6f,%.6f,%.6f,%.6f\n", fm, mi, w, s, d,
            c[0], c[1], c[2], c[3], c[4], (int)run.crown.getFireType(),
            run.crown.getCrownFireSpreadRate(SpeedUnits::FeetPerMinute),
            run.crown.getCrownFractionBurned(),
            run.crown.getFinalSpreadRate(SpeedUnits::FeetPerMinute),
            run.crown.getFinalFlameLength(LengthUnits::Feet),
            run.crown.getCrownFireLengthToWidthRatio());
    }
}
