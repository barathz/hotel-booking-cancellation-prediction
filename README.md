# Hotel Booking Cancellation Prediction

Predicting which INN Hotels Group bookings are likely to be canceled, using logistic regression and decision trees.

## Problem
About one in three bookings (32.8%) is canceled, which costs the hotel revenue and extra effort to resell rooms. The goal is to find what drives cancellations and flag risky bookings in advance.

![Booking status](images/booking_status.png)

## Data
36,275 bookings with 19 columns (stay details, lead time, price, market segment, guest history, booking status). No missing or duplicate rows.

File: [`data/INNHotelsGroup.csv`](data/INNHotelsGroup.csv)

| Column | Description |
|---|---|
| `Booking_ID` | Unique booking identifier |
| `no_of_adults`, `no_of_children` | Guests on the booking |
| `no_of_weekend_nights`, `no_of_week_nights` | Nights booked |
| `type_of_meal_plan` | Meal plan chosen |
| `required_car_parking_space` | 1 if parking is needed |
| `room_type_reserved` | Room type |
| `lead_time` | Days between booking and arrival |
| `arrival_year`, `arrival_month`, `arrival_date` | Arrival date |
| `market_segment_type` | Booking channel or segment |
| `repeated_guest` | 1 if a returning guest |
| `no_of_previous_cancellations`, `no_of_previous_bookings_not_canceled` | Guest history |
| `avg_price_per_room` | Average price per day (euros) |
| `no_of_special_requests` | Number of special requests |
| `booking_status` | Target: canceled or not |

## Approach
1. Exploratory data analysis
2. Dummy encoding and a 70/30 train-test split
3. Logistic regression: multicollinearity (VIF) and p-value checks, threshold tuning
4. Decision trees: unpruned, pre-pruned (grid search) and cost-complexity post-pruned

Recall was the main metric for tuning the trees, to miss fewer cancellations.

## Results (test set)
| Model | Accuracy | Recall | Precision | F1 |
|---|---|---|---|---|
| Logistic regression (threshold 0.50) | 0.805 | 0.631 | 0.730 | 0.677 |
| Logistic regression (threshold 0.37) | 0.797 | 0.737 | 0.669 | 0.701 |
| Logistic regression (threshold 0.42) | 0.804 | 0.703 | 0.694 | 0.699 |
| Decision tree (unpruned) | 0.874 | 0.814 | 0.801 | 0.807 |
| Decision tree (pre-pruned) | 0.618 | 0.862 | 0.453 | 0.594 |
| **Decision tree (post-pruned)** | **0.864** | **0.863** | **0.753** | **0.804** |

The post-pruned tree gives high recall without the large loss of precision seen in the pre-pruned tree.

## Key findings
The strongest predictors in the final tree are lead time, average room price, online booking and number of special requests.

![Feature importance](images/feature_importance.png)

- Longer lead times go with more cancellations.
- Guests with special requests cancel less often.
- Repeat guests rarely cancel (about 1.7%).

## Suggested actions
- Ask for a deposit or reconfirmation on bookings made far in advance.
- Send reminders for high-risk online bookings.
- Encourage guests to add preferences when booking, and test whether it lowers cancellations.

## Limitations
The pruning strength (`ccp_alpha`) was chosen using test-set recall, so the post-pruned test scores are likely optimistic. Choosing it by cross-validation on the training set is the next improvement.

## Repository contents
- `hotel_booking_cancellation.ipynb`: analysis and models
- `data/INNHotelsGroup.csv`: dataset
- `reports/business_report.pdf`: business report
- `images/`: charts used in this README

## How to run
```bash
pip install -r requirements.txt
jupyter notebook hotel_booking_cancellation.ipynb
```