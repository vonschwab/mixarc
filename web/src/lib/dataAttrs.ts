/** Lets a component's props carry any `data-*` attribute (testids, state flags) next to its own. */
export type WithDataAttrs<P> = P & { [attr: `data-${string}`]: string | number | undefined };
