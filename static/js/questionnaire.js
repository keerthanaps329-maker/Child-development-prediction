/**
 * questionnaire.js
 * Sequential 5-Step Screening Wizard Controls & Validation
 * Single Reusable Rating Component Interactivity (Sections 2–4)
 */

function updateScreeningScore() {
  let score = 0;
  for (let i = 1; i <= 10; i++) {
    const el = document.getElementById('q' + i + '_yes');
    if (el && el.checked) {
      score++;
    }
  }
  const badge = document.getElementById('screeningScoreBadge');
  if (badge) {
    badge.innerText = score + ' / 10';
    if (score >= 6) {
      badge.className = 'badge bg-success fs-6 px-3';
    } else if (score >= 4) {
      badge.className = 'badge bg-warning text-dark fs-6 px-3';
    } else {
      badge.className = 'badge bg-danger fs-6 px-3';
    }
  }
}

/**
 * Handle direct button click on 1-10 rating scale
 */
function onRatingChange(field, val) {
  val = parseInt(val, 10);
  const slider = document.getElementById('slider_' + field);
  if (slider) {
    slider.value = val;
  }
  updateRatingBadge(field, val);
  clearFieldWarning(field);
}

/**
 * Handle range slider input and synchronize to 1-10 radio scale
 */
function onRatingSlider(field, val) {
  val = parseInt(val, 10);
  const radio = document.getElementById(field + '_' + val);
  if (radio) {
    radio.checked = true;
  }
  updateRatingBadge(field, val);
  clearFieldWarning(field);
}

/**
 * Update badge text and color based on score value (1-10)
 */
function updateRatingBadge(field, val) {
  const badge = document.getElementById('val_' + field);
  if (badge) {
    badge.innerText = val + ' / 10';
    if (val <= 3) {
      badge.className = 'badge bg-danger text-white fw-bold px-2 py-1 rating-badge';
    } else if (val <= 6) {
      badge.className = 'badge bg-warning text-dark fw-bold px-2 py-1 rating-badge';
    } else {
      badge.className = 'badge bg-success text-white fw-bold px-2 py-1 rating-badge';
    }
  }
}

function clearFieldWarning(field) {
  const card = document.getElementById('card_' + field);
  if (card) {
    card.classList.remove('border-danger', 'bg-danger-subtle');
  }
}

document.addEventListener('DOMContentLoaded', function () {
  updateScreeningScore();

  const form = document.getElementById('screeningWizardForm');
  const alertBox = document.getElementById('wizardValidationAlert');
  const alertMsg = document.getElementById('wizardValidationMsg');
  if (!form) return;

  let clickedAction = 'save_and_continue';
  form.querySelectorAll('button[type="submit"][name="action"]').forEach(function (btn) {
    btn.addEventListener('click', function () {
      clickedAction = btn.value;
    });
  });

  form.addEventListener('submit', function (e) {
    if (clickedAction === 'previous') {
      return;
    }

    const activeStep = parseInt(form.getAttribute('data-active-step') || '1', 10);

    // SECTION 1 VALIDATION
    if (activeStep === 1) {
      const unanswered = [];
      for (let i = 1; i <= 10; i++) {
        const yesEl = document.getElementById('q' + i + '_yes');
        const noEl = document.getElementById('q' + i + '_no');
        if ((!yesEl || !yesEl.checked) && (!noEl || !noEl.checked)) {
          unanswered.push(i);
        }
      }
      if (unanswered.length > 0) {
        e.preventDefault();
        if (alertBox && alertMsg) {
          alertMsg.textContent = 'Please answer all 10 behavioral questions before continuing. Missing question(s): Q' + unanswered.join(', Q') + '.';
          alertBox.classList.remove('d-none');
          alertBox.classList.add('d-flex');
          alertBox.scrollIntoView({ behavior: 'smooth', block: 'center' });
        }
        return;
      }
    }

    // SECTIONS 2, 3, 4 VALIDATION (All numerical questions using rating component)
    if (activeStep >= 2 && activeStep <= 4) {
      const ratingRadios = form.querySelectorAll('input.rating-radio');
      const fields = new Map();
      ratingRadios.forEach(function (radio) {
        const f = radio.getAttribute('data-field');
        const label = radio.getAttribute('data-label') || f;
        if (!fields.has(f)) {
          fields.set(f, label);
        }
      });

      const missing = [];
      fields.forEach(function (label, fieldKey) {
        const checked = form.querySelector('input.rating-radio[name="' + fieldKey + '"]:checked');
        if (!checked) {
          missing.push(label);
          const card = document.getElementById('card_' + fieldKey);
          if (card) {
            card.classList.add('border-danger', 'bg-danger-subtle');
          }
        } else {
          const parsed = parseInt(checked.value, 10);
          if (isNaN(parsed) || parsed < 1 || parsed > 10) {
            missing.push(label);
            const card = document.getElementById('card_' + fieldKey);
            if (card) {
              card.classList.add('border-danger', 'bg-danger-subtle');
            }
          }
        }
      });

      if (missing.length > 0) {
        e.preventDefault();
        if (alertBox && alertMsg) {
          alertMsg.textContent = 'Please provide an integer score (1–10) for all questions in this section before continuing. Unrated question(s): ' + missing.join(', ') + '.';
          alertBox.classList.remove('d-none');
          alertBox.classList.add('d-flex');
          alertBox.scrollIntoView({ behavior: 'smooth', block: 'center' });
        }
        return;
      }
    }
  });
});
