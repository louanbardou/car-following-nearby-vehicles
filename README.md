# Which nearby cars help predict how a driver accelerates on a highway?

A driver mostly follows the car in front. I wanted to know if other cars matter too, using the public NGSIM highway data (I-80 and US-101).

## What I found

From the strongest result to the weakest. Numbers are given as I-80 / US-101.

1. **The second car ahead matters most.** Adding it to my linear model cuts the distance error over 10 s of simulation from 2.33 to 2.19 m (6 % less) / from 3.67 to 3.19 m (13 % less). Collisions go from 4.9 to 2.4 % / from 4.2 to 2.2 % of runs.
2. **A driver's usual following distance helps a little.** I measure it over 20 s. Compared with the same law without it, the error after 30 s goes from 2.86 to 2.78 m (3 % less) / from 5.17 to 4.96 m (4 % less), while another driver's value gives 3.01 / 5.46 m. Collisions rise from 9 to 12 % / from 9 to 17 %.
3. **At a single instant the gain is small.** With the second car ahead, the acceleration error goes from 0.960 to 0.950 m/s² (1.0 % less) / from 1.066 to 1.051 (1.4 % less).
4. **The car behind matters less once I include the past.** On I-80 it passes my neighbor test in 18 % of 20 s windows without the past of the driver and leader, and in 5 % with it.
5. **I can't call this influence.** In simulated traffic, where I know the links, the second car ahead passes the test in 45 % of windows with no link and in 49 % with one.

## The second car ahead

![Distance error and collisions with and without the second car ahead](results/figures/second_leader.png)

Same linear model, same data, one change. The distance error is the gap between the simulated and the real position.

| 10 s simulation | I-80 | US-101 |
|---|---|---|
| Distance error without it | 2.33 m | 3.67 m |
| Distance error with it | 2.19 m | 3.19 m |
| Collisions without it | 4.9 % | 4.2 % |
| Collisions with it | 2.4 % | 2.2 % |

The 95 % intervals on the error differences exclude zero. Looking several cars ahead is a known idea ([Lenz et al.](https://doi.org/10.1007/s100510050618), [Treiber et al.](https://arxiv.org/abs/cond-mat/0404736), [Hoogendoorn and Ossen](https://journals.open.tudelft.nl/ejtir/article/download/3447/3595)). I check it on a later recording period and on a second highway.

## Each driver's distance

![Three example drivers simulated with and without their own distance](results/gifs/g3_driver_distance.gif)

*Median examples for a short, middle and long distance driver. Over 30 s, a driver's own distance beats the law fitted for everyone in 57 % of cases.*

I measure one number per driver over their first 20 s (half of how much farther or closer they stay than the law expects), then simulate the rest.

Distance error after 30 s of simulation (m):

| | I-80 | US-101 |
|---|---|---|
| Law fitted for everyone | 2.99 | 5.10 |
| Same settings, no personal distance | 2.86 | 5.17 |
| **Driver's own distance** | **2.78** | **4.96** |
| Another driver's distance, same lane | 3.01 | 5.46 |

Another driver's number does worse, so the value carries something about the person, their vehicle or the moment. I can't separate the three. Collisions go from 9 % to 12 % on I-80 and from 9 % to 17 % on US-101. Against the law fitted for everyone, the gain is smaller on US-101, and at 10 s my version does slightly worse there. Drivers differ, which is well documented (for example [Kesting and Treiber](https://arxiv.org/abs/0803.4063)).

## Which neighbors pass my test

![Neighbors passing the test on I-80](results/gifs/g1_i80_links.gif)

*I-80 from above. An arrow means the neighbor passes the test in the current 20 s window. It does not prove influence.*

I add fake neighbors (decoys): cars two or three lanes away, or more than 100 m behind. A real neighbor passes if removing it hurts the prediction more than removing 95 % of the decoys.

![Share of windows passing the test, on real data and in simulation](results/figures/summary.png)

- The second car ahead passes in 65 % of windows. The cars on the sides stay close to the decoys.
- The car behind drops from 18 % to 5 % once I include the past of the driver and of the leader.
- In simulation, where I know the true links, the second car ahead passes almost as often without a link (45 %) as with one (49 %). Over all links, the test does little better than chance.

![Simulation with small and large speed changes](results/gifs/g2_sim_excitation.gif)

*Top: true links. Bottom: neighbors that pass.*

## All models

I-80 test is a later period. I never fit anything on US-101.

| Model | Acceleration error, I-80 (m/s²) | Acceleration error, US-101 | Distance error 10 s, I-80 (m) | Distance error 10 s, US-101 |
|---|---|---|---|---|
| Leader only, IDM | 1.027 to 1.237 | 1.204 to 1.616 | 4.10 | 7.80 |
| Leader only, OVRV | 0.971 to 0.982 | 1.094 to 1.124 | 2.44 | 3.61 |
| Linear with past | 0.962 | 1.070 | 2.77 | 3.80 |
| Linear with neighbors | 0.950 | 1.051 | 2.19 | 3.18 |
| Neural with neighbors (3 seeds) | 0.940 to 0.941 | 1.047 to 1.055 | 2.11 to 2.15 | 3.01 to 3.25 |

Each leader only law is fitted twice, on the next instant and on 10 s simulations. The distance columns use the second fit. With my 1 s delay, the fitted IDM parameters are not realistic.

## Models used

| Model | What I use it for | Reference |
|---|---|---|
| OVRV (optimal velocity relative velocity), delayed | Leader only baseline | [Gunter et al.](https://arxiv.org/abs/1905.02108) |
| IDM (Intelligent Driver Model) | Baseline and traffic simulator | [Treiber, Hennecke and Helbing](https://arxiv.org/abs/cond-mat/0002177) |
| OVFL (optimal velocity follow-the-leader), modified | Traffic simulator | [Matin and Delle Monache](https://arxiv.org/abs/2309.11704) |
| Linear regression with past terms | Second car ahead result | least squares |
| Group lasso with stability selection | Choosing the neighbors of the linear model | [Yuan and Lin](https://doi.org/10.1111/j.1467-9868.2005.00532.x), [Meinshausen and Bühlmann](https://arxiv.org/abs/0809.2932) |
| Additive neural network, one small network per neighbor ([PyTorch](https://pytorch.org)) | Neural model with all neighbors | close to [Neural Additive Models](https://arxiv.org/abs/2004.13912) |
| Gradient boosting classifier | Flagging reliable decisions | [scikit-learn](https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.HistGradientBoostingClassifier.html) |
| Ridge regression and k-means | Driver corrections and driver groups | [scikit-learn](https://scikit-learn.org/stable/modules/generated/sklearn.cluster.KMeans.html) |
| Savitzky-Golay filter | Speed and acceleration from positions | [SciPy](https://docs.scipy.org/doc/scipy/reference/generated/scipy.signal.savgol_filter.html) |

## Hypotheses

I wrote H1, H2, H3 and H5 before the experiments. H4 checks reverse causality. I added H6 after the first results.

| | Hypothesis | Result |
|---|---|---|
| H1 | Neighbors improve acceleration prediction | Yes, small: 0.971 to 0.940 m/s² (past terms included) |
| H2 | The second and side leaders beat the decoys | Second leader only |
| H3 | In simulation, longer windows and bigger speed changes help find true links | Weakly |
| H4 | The follower stops mattering once I include the past | Consistent: 18 % to 5 % |
| H5 | In 10 s simulations, neighbors beat the leader only | Yes: on I-80, from 2.44 m to between 2.11 and 2.15 m |
| H6 | A driver's own distance helps | Yes, small |

## Method

- Data: [NGSIM highway trajectories](https://data.transportation.gov/d/8ect-6jqj) from the US Department of Transportation (CC BY-SA 3.0), 10 positions per second. I use I-80 (5,662 vehicle tracks after cleaning) and US-101 (6,088).
- I recompute speed and acceleration from positions (0.9 s filter) and drop tracking errors and lane changes.
- I-80 is split by time into train, validation and test.
- All inputs are at least 1 s old, so the filter can't leak the answer.
- In simulation, the model drives one car while the others replay their recorded motion.
- The simulated traffic uses IDM and a variant of the law studied by [Matin and Delle Monache](https://arxiv.org/abs/2309.11704): 192 runs with known extra links. A classifier meant to flag trustworthy decisions added little.
- The identifiability question comes from [Wang, Delle Monache and Work](https://arxiv.org/abs/2103.08652). I use another method and ask about neighbors instead of parameters.

## Conclusion

My reading is that the car directly ahead does not tell the whole story. When the model also sees the second car ahead, its distance error over 10 s is about 14 cm lower on I-80 and 48 cm lower on US-101, and it hits the car in front about half as often. In meters the gain is modest, but it holds on a later period and on a highway I never used for fitting.

This does not tell me that drivers react to the second car. A driver may watch it and brake earlier. It may also just move first, with the same slowdown reaching the driver through the leader a moment later. Both would give this gain, and my test could not separate them in simulation, where the second car passed with no link almost as often as with one (45 % against 49 %). So these trajectories suggest that the car carries useful information. To say that it causes the reaction, I would need to see what happens when someone changes its speed on purpose.

The car behind taught me to be careful. It passed my test in 18 % of windows, then in 5 % once I added the past of the driver and of the leader. My interpretation is that the follower was mostly echoing what the driver had already done, so the influence probably runs from the driver to the follower.

The distance a driver keeps seems to say something about the person, their vehicle or the moment, although it helps little and adds collisions. Corrections for each driver, driver groups and a classifier for reliable decisions added little too. For traffic models and automated vehicles, I think looking two cars ahead is worth testing further, keeping in mind that a good prediction is not yet an explanation.

## Limits

- Better prediction is not proof of a cause. The second car ahead may just tell in advance what the leader will do.
- I ran some checks after seeing the test results (second car, driver distance, past of the cars), so I want to confirm them on new data.
- Cars on the same road are not independent, so my error bars are probably too small.

## Next

Next, I will try this on data where automated vehicles change speed on purpose, like the [CIRCLES field test](https://arxiv.org/abs/2402.17043). When a controller decides the move, it is easier to see who reacts to it. I will also use cleaner trajectories (I-24 MOTION) to allow delays under 1 s, check whether the second car ahead acts on the driver or only announces what the leader will do, and follow the same drivers over several trips.

On the method side, I will try graph neural networks that learn who interacts with whom (neural relational inference), transfer entropy, knockoff filters to limit false discoveries and a hierarchical Bayesian car-following model. On the control side, I will test whether the learned model is string stable in a simulated platoon, and whether the second car ahead helps to reconstruct traffic when only a few cars are observed.

## Run it

Python 3.12 and ffmpeg. I trained the neural model on one RTX 4090.

```bash
pip install -r requirements.txt
python scripts/download_ngsim.py i-80 us-101
python -m wiw.data
python -m wiw.baselines
python -m wiw.model --taus 1.0 1.2 1.5 --lams 1e-4 1e-3 1e-2 --seeds 3 --epochs 30 --batch 16384 --max-rows 400000 --n-boot 300
python -m wiw.identify sweep --preset full --workers 8 --device cpu --minutes 0
python -m wiw.identify train --preset full
python -m wiw.identify apply
python -m wiw.viz
python -m wiw.figures
python -m wiw.second_leader
python -m wiw.profiles
python -m wiw.headway
python -m wiw.viz_driver
```
