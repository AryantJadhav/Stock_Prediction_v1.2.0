import { DASH, clockTime, percent, price, signed, tone, volume } from '../lib/format'
import { useQuote } from '../lib/market'

/** The selected symbol at a glance: last price, today's change, and the day's range. */
export function QuoteHeader({ symbol, name }: { symbol: string; name: string | null }) {
  const quote = useQuote(symbol)
  const direction = tone(quote?.change)
  return (
    <div className="quote-head" data-testid="quote-head">
      <div className="quote-id">
        <h1>{symbol}</h1>
        <small>{name ?? 'NSE equity'}</small>
      </div>
      <div className="quote-price">
        <b data-testid="ltp">{price(quote?.ltp)}</b>
        <span className={`chg ${direction}`}>
          {signed(quote?.change)} <em>({percent(quote?.changePct)})</em>
        </span>
      </div>
      <dl className="quote-stats">
        <div>
          <dt>Open</dt>
          <dd>{price(quote?.open)}</dd>
        </div>
        <div>
          <dt>High</dt>
          <dd>{price(quote?.high)}</dd>
        </div>
        <div>
          <dt>Low</dt>
          <dd>{price(quote?.low)}</dd>
        </div>
        <div>
          <dt>Prev close</dt>
          <dd>{price(quote?.previousClose)}</dd>
        </div>
        <div>
          <dt>Volume</dt>
          <dd>{volume(quote?.volume)}</dd>
        </div>
        <div>
          <dt>As of</dt>
          <dd>{quote ? clockTime(quote.asOf) : DASH}</dd>
        </div>
      </dl>
    </div>
  )
}
