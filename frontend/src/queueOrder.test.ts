import { describe, expect, it } from 'vitest'
import { moveInList } from './queueOrder'

describe('moveInList', () => {
  it('moves an item before the given index of the original list', () => {
    expect(moveInList(['a', 'b', 'c'], 0, 2)).toEqual(['b', 'a', 'c'])
    expect(moveInList(['a', 'b', 'c'], 0, 3)).toEqual(['b', 'c', 'a'])
    expect(moveInList(['a', 'b', 'c'], 2, 0)).toEqual(['c', 'a', 'b'])
    expect(moveInList(['a', 'b', 'c'], 1, 1)).toEqual(['a', 'b', 'c'])
    expect(moveInList(['a', 'b', 'c'], 1, 2)).toEqual(['a', 'b', 'c'])
  })
})
