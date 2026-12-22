# Labelling guide: how a later judgment treats an earlier precedent

You read one passage from a **later (citing) judgment** and decide how it treats **one earlier
precedent** (named in the `pool_title` column). Write exactly one label in your annotator column.

| Label | Use when the passage… | Typical words |
|---|---|---|
| `followed` | relies on the precedent or applies it as good law | "followed", "relied on", "applied", "squarely covers", "binding" |
| `distinguished` | says the precedent does not apply because the facts or the issue differ | "distinguishable", "not applicable to the facts", "rendered in a different context" |
| `overruled` | declares the precedent, or a proposition in it, wrongly decided or no longer good law | "overruled", "per incuriam", "no longer good law", "cannot be said to lay down the correct law" |
| `doubted` | questions or criticises it, or refers it to a larger bench, but does not overrule it | "doubted", "requires reconsideration", "referred to a larger bench" |
| `mentioned` | cites or summarises it with no clear positive or negative treatment | lists of cases, "reference was made to" |
| `not_this_case` | the passage is not really about this precedent (e.g. "overruled" refers to another case) | |

## Rules

1. **Judge only the named precedent.** A passage often discusses several cases. If the overruling
   is about a different case, the label is `not_this_case` or `mentioned`.
2. **Overruling needs authority.** A smaller bench cannot overrule a larger one; such a passage is
   usually `doubted` (doubt, referral). A High Court cannot overrule the Supreme Court.
3. **Reported overrulings still count.** If the passage says the precedent *was* overruled by
   another (named) judgment, label `overruled` and write the overruling judgment in `notes`.
   The event date should then be that judgment's date; correct it in `notes` if it differs
   from `citing_date`.
4. **Partial overruling counts as `overruled`.** Write the proposition in `notes`
   (e.g. "overruled only on the limitation point").
5. **When in doubt between two labels, pick the weaker one** (`doubted` over `overruled`,
   `mentioned` over `followed`) and explain in `notes`.
6. **Do not look at the `llm_*` columns while labelling.** Hide them, so you are not anchored.

## Process (for the paper)

* Two members label the first 100 rows (`double_annotate = 1`) independently.
  `s3_4_verify.py score` reports Cohen's kappa. Discuss disagreements and fill `adjudicated`.
* After that, every row labelled `overruled` or `doubted` by the LLM is checked by at least one
  member. Only human-verified overrulings are used by System 3.
* Report: number of passages, kappa, LLM accuracy and macro-F1 against the human labels,
  and the precision of the LLM's `overruled` label.
