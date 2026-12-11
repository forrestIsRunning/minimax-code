import { describe, expect, it, vi } from 'vitest';
import { presentTranscriptCell } from '../../src/tui/transcript/presentation/content.js';
import {
  createTranscriptCell,
  type CreateTranscriptCellInput,
} from '../../src/tui/transcript/model.js';
import { TranscriptPresentationController } from '../../src/tui/transcript/presentation/state.js';
import { TranscriptVisibilityProjection } from '../../src/tui/transcript/presentation/visibility.js';
import { TranscriptProjectionWindow } from '../../src/tui/transcript/projection-window.js';
import { TranscriptStore } from '../../src/tui/transcript/store.js';

describe('TranscriptPresentationController', () => {
  it('uses the sanitized Hook title in presentation and search', () => {
    const presentation = presentTranscriptCell(createTranscriptCell({
      id: 'hook', kind: 'warning', status: 'succeeded', createdAtMs: 1,
      title: 'Hook · Stop\x1b]2;PRIVATE\x07', content: 'Report ready',
    }));
    expect(presentation.title).toBe('Hook · Stop');
    expect(presentation.searchText).toContain('hook · stop');
    expect(presentation.searchText).not.toContain('private');
    expect(presentation.rawText).toBe('Report ready');
  });

  it('uses the run timer format in duration summaries and search text', () => {
    const presentation = presentTranscriptCell(
      createTranscriptCell({
        id: 'long-run',
        kind: 'turn-duration',
        status: 'succeeded',
        content: '',
        durationMs: 7_770_999,
        createdAtMs: 1,
      }),
    );
    expect(presentation.summary).toBe('2h9min30s');
    expect(presentation.searchText).toContain('2h9min30s');
  });

  it('previews only live Thinking and collapses settled Thinking in compact mode', () => {
    const running = createTranscriptCell({
      id: 'thinking-running',
      kind: 'thinking',
      status: 'running',
      content: 'Inspecting',
      createdAtMs: 1,
    });
    const settled = (['succeeded', 'failed', 'cancelled'] as const).map((status) =>
      createTranscriptCell({
        id: `thinking-${status}`,
        kind: 'thinking',
        status,
        content: `${status} detail`,
        createdAtMs: 1,
      }),
    );
    const presentation = new TranscriptPresentationController();

    expect(presentation.resolveMainDisplayMode(running)).toBe('preview');
    expect(settled.map((cell) => presentation.resolveMainDisplayMode(cell))).toEqual([
      'collapsed',
      'collapsed',
      'collapsed',
    ]);
    expect(presentation.toggleMainMode()).toBe('detailed');
    expect([running, ...settled].map((cell) => presentation.resolveMainDisplayMode(cell))).toEqual([
      'expanded',
      'expanded',
      'expanded',
      'expanded',
    ]);
    expect(
      [running, ...settled].every(
        (cell) => cell.displayMode === undefined && cell.expanded === undefined,
      ),
    ).toBe(true);
  });

  it('collapses Tool details for every lifecycle state until detailed mode is requested', () => {
    const tools = (['running', 'succeeded', 'failed'] as const).map((status) =>
      createTranscriptCell({
        id: `tool-${status}`,
        kind: 'tool',
        status,
        title: 'bash',
        content: '{"command":"pnpm test"}',
        detail: `${status} output`,
        createdAtMs: 1,
      }),
    );
    const presentation = new TranscriptPresentationController();

    expect(tools.map((cell) => presentation.resolveMainDisplayMode(cell))).toEqual([
      'collapsed',
      'collapsed',
      'collapsed',
    ]);
    presentation.setMainMode('detailed');
    expect(tools.map((cell) => presentation.resolveMainDisplayMode(cell))).toEqual([
      'expanded',
      'expanded',
      'expanded',
    ]);
    expect(presentation.revision).toBe(1);
  });

  it('keeps completed Tool results and structured changes collapsed', () => {
    const completedTool = createTranscriptCell({
      id: 'tool-completed',
      kind: 'tool',
      status: 'succeeded',
      title: 'bash',
      content: '{"command":"pnpm test"}',
      detail: '114 passed',
      createdAtMs: 1,
    });
    const structuredTool = createTranscriptCell({
      id: 'tool-structured',
      kind: 'tool',
      status: 'succeeded',
      title: 'edit',
      content: '{"path":"src/app.ts"}',
      structuredPreview: {
        schemaVersion: 1,
        state: 'applied',
        blocks: [
          {
            kind: 'diff',
            path: 'src/app.ts',
            diff: '- old\n+ new',
            addedLines: 1,
            removedLines: 1,
            truncated: false,
          },
        ],
      },
      createdAtMs: 2,
    });
    const presentation = new TranscriptPresentationController();

    expect(presentation.resolveMainDisplayMode(completedTool)).toBe('collapsed');
    expect(presentation.resolveMainDisplayMode(structuredTool)).toBe('collapsed');
  });
});

describe('TranscriptProjectionWindow with transcript visibility', () => {
  it.each([false, true])(
    'reads the turn count at most once while projecting turns (appendOnly=%s)',
    (appendOnly) => {
      const initial = Array.from({ length: 8 }, (_, index) =>
        projectionCell(`cell-${index}`, `turn-${index}`),
      );
      const store = new TranscriptStore(initial);
      const visibility = new TranscriptVisibilityProjection(store);
      const turnCount = vi.spyOn(visibility, 'turnCount', 'get');
      const window = new TranscriptProjectionWindow(4);

      expect(window.project(visibility, { appendOnly }).cells).toEqual(initial.slice(4));
      // Establishing the anchor also reads the count to find the trailing window.
      expect(turnCount.mock.calls.length).toBeLessThanOrEqual(2);

      turnCount.mockClear();
      const appended = projectionCell('cell-8', 'turn-8');
      store.upsert(appended);
      expect(window.project(visibility, { appendOnly }).cells).toEqual([
        ...initial.slice(4),
        appended,
      ]);
      // An established append-only anchor goes straight to projecting turns.
      // The bounded anchor also reads the count to check whether it must roll.
      expect(turnCount.mock.calls.length).toBeLessThanOrEqual(appendOnly ? 1 : 2);
    },
  );

  it.each([false, true])(
    'projects complete frames through PTC folds, window growth, and edit cancellation (appendOnly=%s)',
    (appendOnly) => {
      const earlier = projectionCell('earlier', 'earlier');
      const recent = projectionCell('recent', 'recent');
      const prompt = projectionCell('ptc-prompt', 'ptc', { kind: 'user', createdAtMs: 2 });
      const program = projectionCell('ptc-program', 'ptc', {
        kind: 'tool',
        title: 'run_code',
        toolCallId: 'ptc-program',
      });
      const failed = programChild('failed', 'failed');
      const hidden = programChild('hidden', 'succeeded');
      const interrupted = programChild('interrupted', 'cancelled');
      const firstTail = programChild('first-tail', 'succeeded');
      const secondTail = programChild('second-tail', 'succeeded');
      const thirdTail = programChild('third-tail', 'succeeded');
      const editPrompt = projectionCell('edit-prompt', 'edit-turn', {
        kind: 'user',
        sourceMessageId: 'edit-message',
      });
      const duration = projectionCell('edit-duration', 'edit-turn', {
        kind: 'turn-duration',
        durationMs: 1000,
      });
      const warning = projectionCell('warning', 'warning-turn', { kind: 'warning' });
      const store = new TranscriptStore([
        earlier,
        recent,
        prompt,
        program,
        failed,
        hidden,
        interrupted,
        firstTail,
        secondTail,
      ]);
      const visibility = new TranscriptVisibilityProjection(store);
      const window = new TranscriptProjectionWindow(2, 3, 3, 7);
      const project = () => window.project(visibility, { appendOnly });

      const firstFold = createTranscriptCell({
        id: 'projection-fold:ptc:first-tail',
        kind: 'final-summary',
        status: 'succeeded',
        content: '… 1 earlier steps folded',
        turnId: 'ptc',
        createdAtMs: 2,
        updatedAtMs: 3,
      });
      const firstProgram = {
        ...program,
        ptcFoldedChildren: { calls: 1, failed: 0, interrupted: 0 },
      };
      const initial = {
        cells: [recent, prompt, firstFold, firstProgram, failed, interrupted, firstTail, secondTail],
        hiddenTurns: 1,
        foldedCells: 1,
        visitedCells: 8,
        windowRolls: 0,
      };
      expect(project()).toStrictEqual(initial);

      store.upsert(thirdTail);
      const nextFold = {
        ...firstFold,
        id: 'projection-fold:ptc:second-tail',
        content: '… 2 earlier steps folded',
      };
      const nextProgram = {
        ...program,
        ptcFoldedChildren: { calls: 2, failed: 0, interrupted: 0 },
      };
      const grown = {
        ...initial,
        cells: appendOnly
          ? [...initial.cells, thirdTail]
          : [recent, prompt, nextFold, nextProgram, failed, interrupted, secondTail, thirdTail],
        foldedCells: appendOnly ? 1 : 2,
        visitedCells: 9,
      };
      expect(project()).toStrictEqual(grown);

      store.upsert(editPrompt);
      store.upsert(duration);
      const beforeWarning = {
        ...grown,
        cells: [...grown.cells, editPrompt, duration],
        visitedCells: 11,
      };
      expect(project()).toStrictEqual(beforeWarning);

      store.upsert(warning);
      const afterWarning = appendOnly
        ? { ...beforeWarning, cells: [...beforeWarning.cells, warning], visitedCells: 12 }
        : {
            cells: [editPrompt, duration, warning],
            hiddenTurns: 3,
            foldedCells: 0,
            visitedCells: 3,
            windowRolls: 1,
          };
      expect(project()).toStrictEqual(afterWarning);

      // Editing the latest user message also masks its duration and the subsequent warning.
      visibility.hideFromSourceMessage('edit-message');
      expect(project()).toStrictEqual({ ...grown, windowRolls: afterWarning.windowRolls });

      visibility.hideFromSourceMessage(undefined);
      expect(project()).toStrictEqual({ ...afterWarning, windowRolls: appendOnly ? 0 : 2 });
    },
  );
});

function projectionCell(
  id: string,
  turnId: string,
  overrides: Partial<CreateTranscriptCellInput> = {},
) {
  return createTranscriptCell({
    id,
    turnId,
    kind: 'assistant',
    status: 'succeeded',
    content: id,
    createdAtMs: 1,
    ...overrides,
  });
}

function programChild(id: string, status: CreateTranscriptCellInput['status']) {
  return projectionCell(id, 'ptc', {
    kind: 'tool',
    title: 'read',
    status,
    toolCallId: id,
    parentToolCallId: 'ptc-program',
    createdAtMs: 3,
  });
}
