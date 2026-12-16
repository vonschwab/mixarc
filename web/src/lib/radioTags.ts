/** Mixcloud accepts five tags per show. */
export const MAX_SHOW_TAGS = 5;

/** How many genre tags fit beside the channel tag, which is always sent first. */
export function tagSlots(channelName?: string | null): number {
  return MAX_SHOW_TAGS - (channelName ? 1 : 0);
}
