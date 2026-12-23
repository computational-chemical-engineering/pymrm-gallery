# Message checks

Nine questions about what a page *says*. The writer answers them before handing over,
`gallery-source-reviewer` answers them from the source, the fixer applies them to every sentence they change. The
numbers can all be right and the page still mislead. They come from
51 double-checked errors on 15 published pages (Dec 2026).

Apply them to: the bold opening, title, description, "What pymrm adds", Reuse, Corrections, figure
titles, meta.yaml and the models.yaml entry. A fault is repaired in every place that carries it.

**Q1. Is that what the source prints?** Read the passage, equation or figure on the page image
(300 ppi or more), not in a text layer, a ledger or the page's own notes. Check the definition behind
each symbol (which Reynolds number, which bed, which percentage). Of a figure, write your own reading
down with its error before you look at the page's value. A "misprint" needs a check of the numbers that could refute it.

**Q2. Does the page say that something is absent?** "Not stated", "the only", "cannot be recovered",
"not published", "nobody": search the whole paper for it, including nomenclature, captions,
figures and appendices, and the other sources on disk. If that was not done, the sentence goes.

**Q3. Is the conclusion as narrow as its evidence?** Name the cases it was computed for. "Never",
"only", "any", "safe", "exact" need the whole range. Refit the other constants or try the rival
model: if it does as well, the data do not "need" or "show" it. Does the page contradict itself?

**Q4. Does each comparison change one thing?** Same quantity, same basis, same definition on both
sides; what is held fixed and under which conditions is in the sentence. Is the plotted measure
the thing it is named for?

**Q5. Does the reuse advice work?** Run each piece once in a scratch copy, away from the page's own
parameters, against an independent answer. Advice that was not run goes.

**Q6. Who said it first?** What the source or a textbook already has is credited there. "This page
adds" names only what is in no source read for the page.

**Q7. Was the cause removed and the effect seen to go?** Otherwise write "cause not established".

**Q8. Is the headline number right?** Recompute it by a route that shares no code with the page;
check the sign, the unit, the limits and the point where it is evaluated.

**Q9. What was left out?** List the tables, figures and ranges of the source on the same quantity
that the page does not use, and test the message on them.

## The opening

At most five sentences, one message, its conditions in it, readable without the paper, the same
words in index.py and README.md, supported by claims. State a weaker message rather than a list of exceptions.

## Corrections

A correction is new text and is checked as such, by someone who neither found the error nor wrote
the repair: all nine questions on each changed sentence, before reading the audit. A replacement text
proposed by a reviewer is checked too. Look for the old wording in all other files.
