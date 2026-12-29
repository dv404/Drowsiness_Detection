export const HIGH = 0.55;
const HOLD = 600;

export class WarningPolicy {
  since = null;
  update(time, sequence, score) {
    // Speaking and wide mouth openings can produce a strong model response.
    // Require three recent samples with narrowed eyes or a downward pose change.
    const supporting = sequence.filter(([eyes, , pose]) => eyes >= 0.4 || pose >= 0.3);
    if (score >= HIGH) this.since ??= time;
    else this.since = null;
    return supporting.length >= 3 && this.since !== null && time - this.since >= HOLD;
  }
}
