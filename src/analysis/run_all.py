"""Run every analysis script in order (each also runs on its own)."""

import appendix_table
import confidence_by_prompt
import confusion_by_identity
import rq1_emotion
import rq3_identity
import yes_no_by_prompt

for module in (yes_no_by_prompt, rq1_emotion, rq3_identity, confusion_by_identity, confidence_by_prompt,
               appendix_table):
    print(f"\n===== {module.__name__} =====")
    module.main()
