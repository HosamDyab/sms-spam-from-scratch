![sms-spam-from-scratch, by Hosam Dyab](docs/banner.webp)

# sms-spam-from-scratch

[![CI](https://github.com/HosamDyab/sms-spam-from-scratch/actions/workflows/ci.yml/badge.svg)](https://github.com/HosamDyab/sms-spam-from-scratch/actions/workflows/ci.yml)

A Naive Bayes filter for SMS spam and smishing, written without NumPy or scikit-learn. The mathematics is about 40 lines of Python, and every decision can be explained word by word.

![sms-spam-from-scratch running in a terminal](docs/screenshot.webp)

### [Try it in your browser](https://hosamdyab.github.io/#try)

Paste your own text and see the result. Nothing is sent anywhere: the browser version gives the same answers as this Python version.

## Install and run

```bash
git clone https://github.com/HosamDyab/sms-spam-from-scratch && cd sms-spam-from-scratch
pip install .
sms-spam train
sms-spam check "URGENT! Your parcel is held. Pay the fee of £2 at www.example.com now"
```

```text
SPAM  1.000
  +7.27  urgent !
  +7.08  ! your
  +5.63  _url_
  +4.94  at _url_
  +3.97  _money_
```

Positive weights point to spam, negative ones to a normal message.

## How it works

```mermaid
flowchart LR
    M[Message] --> N[Generalise<br/>links, money, numbers]
    N --> T[Words and word pairs]
    T --> P["log prior + sum of log P(token | class)"]
    P --> S[Spam probability]
    S --> D{0.9 or higher?}
```

## Results

Five-fold cross-validation on the SMS Spam Collection (5,171 unique messages):

| Precision | Recall | F1 | False positive rate |
|---|---|---|---|
| 96.7% | 94.2% | 95.4% | 0.46% |

| | Flagged | Passed |
|---|---|---|
| **Spam** | 615 | 38 |
| **Normal** | 21 | 4,497 |

What made the difference:

- **Links, amounts and phone numbers become placeholders.** A new scam number then carries the same evidence as an old one.
- **Repeated messages were removed first.** Spam campaigns reuse text, and copies in both training and test data would inflate the result.
- **The threshold is 0.9**, since losing a real message is worse than seeing a spam message.

## Limits

The messages are English and were collected before 2012. German or Arabic text, and today's parcel scams, need new training data.

## Tests

![Test run of sms-spam-from-scratch, shortened](docs/tests.webp)

## Development

```bash
pip install -e ".[dev]"
pytest && ruff check .
```

Data: T. Almeida, J. Gómez Hidalgo, [SMS Spam Collection](https://archive.ics.uci.edu/dataset/228/sms+spam+collection), UCI Machine Learning Repository, CC BY 4.0.

MIT, see [LICENSE](LICENSE).
