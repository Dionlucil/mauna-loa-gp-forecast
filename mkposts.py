import json
R="github.com/Dionlucil/mauna-loa-gp-forecast"
P={}
P[1]=dict(
li="""Part 1 of 4. Can a Gaussian process forecast atmospheric CO2 better than a trend plus harmonics?

I am using NOAA's monthly CO2 record from Mauna Loa: 824 months from March 1958 to October 2026, ranging from 312.4 to 432.3 ppm. The growth rate rose from 0.77 ppm per year in the 1960s to 2.38 in the 2010s, and a yearly cycle with a swing of 6.3 ppm (peak in May, trough in October) sits on top.

The test: eleven forecast cut-offs, each forecasting the next 36 months from data available at the time. Method and equations next.

#DataScience #TimeSeries #Python""",
x="Part 1 of 4. Can a Gaussian process forecast CO2 better than a trend plus harmonics? NOAA Mauna Loa monthly data, 824 months, 1958 to 2026. Growth went from 0.77 ppm/yr (1960s) to 2.38 (2010s). Eleven cut-offs, 36-month forecasts. #DataScience #TimeSeries",
th="Part 1 of 4. Can a Gaussian process forecast atmospheric CO2 better than a trend plus harmonics? I am using NOAA's monthly Mauna Loa record, 824 months from 1958 to 2026. Growth rose from 0.77 ppm per year in the 1960s to 2.38 in the 2010s, with a 6.3 ppm yearly swing on top. Eleven cut-offs, each forecasting the next 36 months.")
P[2]=dict(
li="""Part 2 of 4. Method and equations.

A Gaussian process has posterior mean K*^T (K + s^2 I)^-1 y and covariance K** - K*^T (K + s^2 I)^-1 K*, where s^2 is the noise variance. Hyperparameters come from maximising the log marginal likelihood. The kernel adds a smooth long-term term, a yearly periodic term (period fixed at one year) that is allowed to drift, a rational-quadratic term for medium-term irregularity, and short-term noise, following Rasmussen and Williams (2006, section 5.4.3).

I compare it with seasonal naive plus drift and with least-squares quadratic trend plus two annual harmonics. Each December from 2012 to 2022 is a cut-off, trained on earlier data only. The score is RMSE and the share of held-out months inside the 95% interval.

#DataScience #MachineLearning #Statistics""",
x="Part 2 of 4. GP posterior mean: K*^T (K+s^2 I)^-1 y. Kernel = long-term + yearly periodic (period fixed at 1 year) + rational quadratic + noise. Rivals: seasonal naive with drift, quadratic trend plus 2 harmonics. Cut-offs every Dec 2012-2022. #DataScience #Statistics",
th="Part 2 of 4. A Gaussian process has posterior mean K*^T (K+s^2 I)^-1 y, with hyperparameters set by the log marginal likelihood. My kernel adds a long-term term, a yearly periodic term with the period fixed at one year, a rational-quadratic term and noise. I compare it with seasonal naive plus drift and with a quadratic trend plus two annual harmonics, at eleven December cut-offs from 2012 to 2022.")
P[3]=dict(
li="""Part 3 of 4. Forecast error by horizon, pooled over the eleven cut-offs (RMSE in ppm).

Months 1 to 12: Gaussian process 0.47, seasonal naive 0.68, harmonic regression 1.03.
Months 13 to 24: 0.81, 0.96 and 1.23.
Months 25 to 36: 1.05, 1.10 and 1.44.

The gap between the Gaussian process and seasonal naive is largest in the first year and almost closes by year three. These windows overlap, so they are not eleven independent trials.

#DataScience #DataVisualization #TimeSeries""",
x="Part 3 of 4. 36-month CO2 forecast RMSE (ppm), 11 cut-offs. Months 1-12: GP 0.47, seasonal naive 0.68, harmonic regression 1.03. Months 25-36: 1.05, 1.10, 1.44. The GP edge over seasonal naive shrinks with horizon. Overlapping windows. #DataScience #TimeSeries",
th="Part 3 of 4. Forecast error by horizon in ppm, pooled over eleven cut-offs. Months 1 to 12: Gaussian process 0.47, seasonal naive 0.68, harmonic regression 1.03. Months 25 to 36: 1.05, 1.10 and 1.44. The Gaussian process lead over seasonal naive is largest in year one and nearly gone by year three. The windows overlap, so they are not independent trials.")
P[4]=dict(
li=f"""Part 4 of 4. Results.

Over all 36 months the RMSE is 0.81 ppm for the Gaussian process on the raw series, 0.82 on trend residuals, 0.93 for seasonal naive plus drift and 1.24 for harmonic regression. The raw-series Gaussian process beat seasonal naive in 9 of 11 cut-offs and harmonic regression in 8 of 11. Its 95% intervals held 93% of held-out months; the harmonic regression's held 74%.

Caveats: overlapping windows, one series, and a global quadratic trend that underpredicts recent growth (mean error -1.08 ppm) makes the harmonic baseline weak. Its intervals also assume independent residuals, which monthly CO2 does not have.

Notebook, README and cards: {R}

#DataScience #TimeSeries #Python""",
x=f"Part 4 of 4. 36-month RMSE: GP 0.81 ppm, seasonal naive 0.93, harmonic regression 1.24. GP 95% intervals held 93% of months, harmonic 74%. Caveats: overlapping windows, one series. Code: {R} #DataScience #TimeSeries",
th=f"Part 4 of 4. Over 36 months the RMSE is 0.81 ppm for the Gaussian process, 0.93 for seasonal naive plus drift and 1.24 for harmonic regression. The Gaussian process beat seasonal naive in 9 of 11 cut-offs, and its 95% intervals held 93% of months against 74% for the harmonic model. Caveats: overlapping windows, one series, and a weak global quadratic baseline. Notebook: {R}")
for k,v in P.items(): print(k,{a:len(b) for a,b in v.items()})
json.dump(P,open("posts.json","w",encoding="utf-8"),indent=1,ensure_ascii=False)
