# Likely questions and short answers

**Why didn't you use Sahibinden or Hepsiemlak?**
They blocked our automated requests, and we did not try to get around that. Emlakjet's terms forbid scraping without written permission. We used Coldwell Banker and Century 21, where we found no scraping ban, with a three-second pause between pages.

**Is 449 flats enough?**
It is enough for a city-wide comparison with uncertainty shown. It is not enough to judge most neighborhoods, so we only score the 15 areas with at least 5 adverts. A small metro premium could still be hidden in our data.

**So is the metro worth nothing?**
No. We found no *clear* premium after comparing similar flats in similar places. The estimate is −4.6%, with a 95% range from −11.3% to +2.5%.

**Why did 15% become −5%?**
The +15% compares flats of the same size, age and features. Stations are also in central places with many cafés and shops. Once we compare similar places, the difference disappears.

**Could the cafés be there because of the metro?**
Yes, and that is a real weakness. If we leave cafés and restaurants out, the estimate is +5.1% (−1.9 to +12.6), which is still not clear. See the last backup slide.

**Why 1 km?**
It is a walk of roughly 15 minutes, so a reasonable meaning of "close". We also tested 500 m to 2 km, and no clear premium appeared.

**How do you know an advert's claim is false?**
We measured from its map pin to the nearest open station, then read all 17 claims that failed. A failed claim can also mean a wrong map pin, so we do not accuse anyone of lying. At 2 km, 94% of the claims are true.

**What do precision and recall mean here?**
Precision: of the adverts that claim to be close, 74% are. Recall: of the flats that are close, 43% say so.

**Why did you hold out whole neighborhoods?**
Flats in one area are alike. If the same area is in training and testing, the model can memorize it and look better than it is.

**Is Alacaatlı overpriced?**
Its asking rents are about 17% above what our model expects. The model does not see everything, for example view or building quality, so it is a sign to compare, not proof.

**Why a random forest?**
It had the lowest error of the three models we tested: 8,019 TL on average, against 14,133 TL for a simple guess. We picked it using the same test scores, so the real error may be slightly higher.

**Did you collect personal data?**
We removed phone numbers, emails and agent names, then checked the text again and removed the few that were left.

**What would you do next?**
Collect the same data again after a new line opens, and compare rents before and after. That would be much stronger evidence.
