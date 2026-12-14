# behave oracle

Generates `crates/simfire-core/tests/data/behave_reference.csv`: surface fire outputs from the
USFS [`behave`](https://github.com/firelab/behave) library (the BehavePlus engine, public
domain) for every standard fuel model × 4 moisture scenarios × 3 slopes × 3 wind directions ×
2 canopy settings, with Rothermel's wind limit off (4 winds, 12,720 cases, the BehavePlus
default) and on (5 winds up to 60 mph, 19,080 cases, of which 2,763 hit the limit). The last
two columns say whether the limit was on and whether behave applied it. `cargo test` compares
the Rust model against it (`tests/behave_parity.rs`).

The behave source is not vendored: clone it from GitHub (public domain, no account needed).
The references were last regenerated (2026-12-10) from behave commit
`3ca33d5b919d4253b411bfb6464b4c872dda6fc9`; the limit-off rows were byte-identical to those
from the earlier, unrecorded checkout. Check out that commit to reproduce them exactly:

```bash
W=$(mktemp -d)   # a fresh private directory; the commands below use $W in the same shell
git clone https://github.com/firelab/behave $W/behave
git -C $W/behave checkout 3ca33d5b919d4253b411bfb6464b4c872dda6fc9
B=$W/behave/src/behave
c++ -std=c++17 -O2 -w -I$B oracle.cpp $(ls $B/*.cpp | grep -v client.cpp) -o $W/oracle
$W/oracle > ../../crates/simfire-core/tests/data/behave_reference.csv
```

The fuel table `crates/simfire-core/src/fuel_table.rs` is generated from the same source:

```bash
python tools/gen_fuel_table.py $B/fuelModels.cpp > crates/simfire-core/src/fuel_table.rs
cargo fmt
```

`spot_oracle.cpp` generates `crates/simfire-core/tests/data/spot_reference.csv` (maximum
surface-fire and active crown fire spotting distance, and firebrand ignition probability; 360
cases) the same way:

```bash
c++ -std=c++17 -O2 -w -I$B spot_oracle.cpp $(ls $B/*.cpp | grep -v client.cpp) -o $W/spot_oracle
$W/spot_oracle > ../../crates/simfire-core/tests/data/spot_reference.csv
```

With the argument `terrain` the same binary generates
`crates/simfire-core/tests/data/spot_terrain_reference.csv`: flat and mountainous-terrain
(ridge/valley) maximum spotting distances from surface fires (1,800 cases), active crown fires
(192) and torching trees (3,024, all 14 species):

```bash
$W/spot_oracle terrain > ../../crates/simfire-core/tests/data/spot_terrain_reference.csv
```

`crown_oracle.cpp` generates `crates/simfire-core/tests/data/crown_reference.csv` (Scott &
Reinhardt crown fire runs, 3,360 cases, including two moisture scenarios too wet for fuel model
10; regenerated 2026-12-13 at the same behave commit, when those were added, with the earlier
2,016 rows byte-identical):

```bash
c++ -std=c++17 -O2 -w -I$B crown_oracle.cpp $(ls $B/*.cpp | grep -v client.cpp) -o $W/crown_oracle
$W/crown_oracle > ../../crates/simfire-core/tests/data/crown_reference.csv
```
