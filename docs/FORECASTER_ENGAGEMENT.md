# Talking to forecasters before claiming user value (item 5)

I cannot do these conversations. This is the plan and the material, ready to use.

## Who to ask (public roles; contact through their official channels)
* CNRFC hydrologists / HAS meteorologists - issue the official GUEC1 forecast (cnrfc.noaa.gov; the archive page lists a webmaster contact).
* NWS Weather Forecast Office for the San Francisco Bay Area - issues flood warnings for the lower Russian River.
* Sonoma County emergency management and Sonoma Water (reservoir operators) - act on the forecasts.
* A local floodplain manager or Guerneville-area emergency coordinator - the end user at the sharp end.

## One-page pre-read to send (facts only)
* What it is: a +1 to +24 h stage forecast for USGS 11467000 with 90% intervals; research prototype, not an operational product.
* What was measured (out-of-sample, Oct 2024 - Nov 2026, 3 flood storms): see reports/RESULTS.md. +6h flood-hour RMSE 0.32 ft vs
  2.23 ft for persistence; +24h is weak. Intervals are about 83-86% (not 90%) in flood hours at short lead times.
* What it is NOT: no rain forecast input yet, no inundation mapping, not compared to the official forecast yet (data requested).

## Interview guide (30 minutes, ask open questions first, do not demo before question 4)
1. Walk me through the last flood event: what information did you look at, when, and what decision followed?
2. Which lead times matter for decisions (evacuation, road closures, reservoir release)? What lead time is missing today?
3. When the official forecast was wrong or late, what did that cost?
4. (Show the +6h/+12h hydrograph with its interval.) What would make you trust or ignore this?
5. What does an interval need to look like to be usable? Is a 10% miss rate acceptable at 32 ft? At 35 ft?
6. What should the system do when its inputs fail? (abstain / show last forecast / show wider band) - which is least bad?
7. Who else must see this, and in what form (map, text alert, API)? What would you never want automated?
8. What evidence would you need before using it: how many events, compared with what, over how long?

## Shadow-mode pilot (no operational use)
* Run the service alongside the real workflow for one wet season; every call is logged (logs/requests.jsonl, no personal data).
* Weekly: `python run_pipeline.py monitor` - input drift, abstention rate, latency and, once observations arrive, RMSE vs validation.
* After each event, forecasters grade each forecast with the form below; compare with the official forecast (item 1 harness).

## Feedback form (per forecast / per event)
| Question | Scale |
|---|---|
| Was the forecast available early enough to be useful? | 1-5 |
| Was the stage/crest forecast accurate enough for your decision? | 1-5 |
| Was the interval believable? Too wide / about right / too narrow | 3 options |
| Would it have changed your action? Which? | free text |
| Any false alarm or miss you would not tolerate? | free text |

## Decision rule for claiming value
Do not claim user value until: (a) at least 5 independent flood events are scored in shadow mode, (b) the model is not worse than
the official forecast at +6h and +12h for stage at/above 29 ft, (c) at least two forecasters say it would have changed or improved a
decision, and (d) the regression gate (`python run_pipeline.py check`) is green on the exact version that was tested.
