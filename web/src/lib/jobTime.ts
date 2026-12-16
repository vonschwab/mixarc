/** When a job was made: the time for today, the date and time for any other day. */
export function formatJobTime(
  ts?: number | null,
  now: Date = new Date(),
  locale?: string,
): string {
  if (!ts) return "";
  const d = new Date(ts * 1000);
  const time = d.toLocaleTimeString(locale, { hour: "numeric", minute: "2-digit" });
  const sameDay = d.getFullYear() === now.getFullYear()
    && d.getMonth() === now.getMonth()
    && d.getDate() === now.getDate();
  if (sameDay) return time;
  const date = d.toLocaleDateString(locale, {
    month: "short",
    day: "numeric",
    ...(d.getFullYear() === now.getFullYear() ? {} : { year: "numeric" }),
  });
  return `${date}, ${time}`;
}
