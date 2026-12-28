"""Два исследовательских режима перезапуска. Не меняют рабочую политику М4."""
from dataclasses import dataclass
from decimal import Decimal as D


@dataclass
class Recovery:
    wait: int | None
    peak: D
    status: str = "normal"
    elapsed: int = 0
    local_peak: D = D(0)
    resumes: int = 0

    def observe(self, equity, flat, *, count=False):
        self.peak = max(self.peak,equity)
        if self.wait is None:
            self.status = "pause" if equity<=self.peak*D(".90") else "normal"
            return self.status
        if equity <= self.peak*D(".80") or self.status=="halt":
            self.status="halt"
        elif equity >= self.peak:
            self.status="normal"
            self.elapsed=0
        elif self.status=="normal" and equity<=self.peak*D(".90"):
            self.status="pause"
            self.elapsed=0
        elif self.status=="reduced":
            self.local_peak=max(self.local_peak,equity)
            if equity<=self.local_peak*D(".95"):
                self.status="pause"
                self.elapsed=0
        elif self.status=="pause" and not flat:
            self.elapsed=0
        elif self.status=="pause" and count and self.wait is not None:
            self.elapsed+=1
            if self.elapsed>=self.wait:
                self.status="reduced"
                self.local_peak=equity
                self.resumes+=1
        return self.status

    @property
    def factor(self):
        return {"pause":D(0),"halt":D(0),"normal":D(1),"reduced":D(".5")}[self.status]
