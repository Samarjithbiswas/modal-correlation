# modal-correlation

Tools for correlating an experimental modal model against a finite-element one:
the Modal Assurance Criterion (MAC), MAC-based mode pairing, the coordinate MAC
(COMAC), and a frequency-and-MAC correlation table. Pure NumPy, small enough to
read.

When you validate an FE model against a modal test, three things always go wrong
before you even look at the numbers: the modes come out in a different order,
each eigenvector has an arbitrary sign and scale, and the test picks up spurious
modes the model does not have. This package handles all three so you can get to
the actual question, which modes agree and which DOFs are to blame when they do
not.

## What is in here

- `mac` — MAC between two shapes, the full cross-MAC matrix between two sets, and
  the auto-MAC of a set against itself (its off-diagonal terms reveal modes the
  sensor layout cannot distinguish).
- `pair_modes` — greedy best-MAC pairing that never reuses an analysis mode and
  drops matches below a MAC threshold, reporting them as unpaired.
- `comac` — coordinate MAC: a per-DOF agreement score that points at the sensor
  location responsible for poor correlation. Sign-aligned per mode first, so it
  is not fooled by the arbitrary global sign of an eigenvector.
- `correlation_table` / `format_table` — pair the modes, then tabulate matched
  frequencies, the signed frequency error, and the MAC.

## Install

```bash
pip install -e .
```

Python 3.9+, NumPy. Matplotlib only for the example.

## Use

```python
import numpy as np
from modal_correlation import correlation_table, format_table, comac

# test and analysis: (n_dof, n_modes) arrays sampled at the SAME sensor DOFs
rows = correlation_table(test_modes, test_freqs,
                         fe_modes, fe_freqs, mac_threshold=0.5)
print(format_table(rows))
```

```
test  ana   f_test    f_ana    df%     MAC
------------------------------------------
   1    0    47.698   48.000    0.63  1.000
   0    1   123.012  121.000   -1.64  1.000
   3    2   130.482  133.000    1.93  0.965
   ...
```

`examples/plate_correlation.py` builds a synthetic reordered-and-noised case,
pairs it, prints the table, and saves the cross-MAC matrix as an image.

## The MAC, briefly

```
MAC(a, b) = |a^H b|^2 / ((a^H a)(b^H b))
```

It is 1 when two shapes are identical up to scale and sign, 0 when they are
orthogonal, and it is exactly the quantity you want for pairing because it throws
away the parts of an eigenvector that carry no physical meaning.

## Tests check the maths, not just execution

```bash
python -m pytest tests -q
```

- MAC of a shape with itself is 1, and stays 1 under arbitrary scaling and sign
- MAC of orthogonal shapes is 0; the cross-MAC matrix matches the scalar MAC cell
  by cell
- pairing recovers a known permutation of rescaled, sign-flipped modes, and never
  reuses an analysis mode
- a below-threshold spurious test mode is reported as unpaired
- COMAC is 1 everywhere for identical sets and drops at a deliberately corrupted
  DOF while the others stay above 0.99
- the frequency error has the right sign and magnitude

## Limits, stated plainly

- **Real modes.** The code accepts complex eigenvectors but the examples and the
  intuition assume real (normal) modes. Heavily damped, genuinely complex modes
  need complex-mode indicators (MACX and friends) that are not implemented here.
- **Common DOF set assumed.** Test and analysis shapes must already be reduced to
  the same measured DOFs. Sensor-to-node mapping and model reduction (Guyan, SEREP)
  are upstream of this package.
- **Greedy pairing**, not a global optimal assignment. For the well-separated
  modes this is meant for the two agree; for dense, badly aliased sets a global
  assignment can differ.
- **No model updating.** This tells you where and how badly the model disagrees;
  it does not change the model to fix it.

## Licence

MIT.
