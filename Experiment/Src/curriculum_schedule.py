from progressive_schedule import ProgressivePolicy,ProgressiveSchedule
class CurriculumSchedule(ProgressiveSchedule):
    def observe(self,value,competence):
        p=self.policy;used=self.percent;previous_bad=self.stage_bad
        # The inherited plateau controller remains the final 100% controller.
        event=super().observe(value)
        ratio=float(competence["ratio"])
        if used<100 and event["increase_data"]:
            mastered=ratio<=1.1
            fallback=previous_bad+1>=12
            if not (mastered or fallback):
                self.stage_records.pop()
                self.percent=used;self.stage_epoch=event["stage_epoch"]
                self.stage_best=event["stage_best"];self.stage_bad=previous_bad+1
                event.update(increase_data=False,next_training_percent=used)
            else:
                event["advance_reason"]="mastery_and_plateau" if mastered else "stalled_exploration"
        event.update(competence_ratio=ratio,competence_mse=float(competence["mse"]),
                     reference_probe_mse=float(competence["reference_mse"]))
        return event
