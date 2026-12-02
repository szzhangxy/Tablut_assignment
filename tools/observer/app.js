'use strict';

const $ = id => document.getElementById(id);
const sides = ['attacker', 'defender'];
const outcomes = ['attacker_win', 'defender_win', 'draw'];
const sideLabel = {attacker: '攻击方', defender: '防守方'};
const resultLabel = {attacker_win: '攻击方胜', defender_win: '防守方胜', draw: '和棋', in_progress: '未结束', error: '执行失败'};
const batchLabel = {queued: '排队中', running: '运行中', completed: '已完成', cancelled: '已停止', interrupted: '已中断', failed: '执行失败'};
const reasonLabel = {
    repeated_position: '重复局面', 'repeated position': '重复局面', king_escaped: '国王逃脱',
    king_captured: '国王被捕', fewer_than_two_attackers: '攻击方少于两枚棋子',
    no_legal_moves: '无合法走法', timeout: '机器人超时', illegal_move: '机器人走法非法',
    exception: '机器人异常', worker_error: '对局进程异常', worker_timeout: '对局进程超时',
    'framework terminal result; exact cause unavailable': '结束原因未记录',
};
const initial = ['...AAA...', '....A....', '....D....', 'A...D...A', 'AADDKDDAA',
    'A...D...A', '....D....', '....A....', '...AAA...'];

let versions = [];
let runs = [];
let batches = [];
let game, selection, targets = [], humanBusy = false, gamePollTimer, gamePollId = null;
let activeRun, ply = 0, decisionsByPly = new Map(), replayRequest = 0;
let batch, pollTimer, batchRequest = 0;

async function api(path, payload) {
    const options = payload === undefined ? {} : {
        method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify(payload),
    };
    const response = await fetch(path, options);
    const data = await response.json();
    if (!response.ok) throw new Error(data.error || response.statusText);
    return data;
}

function text(tag, value, className) {
    const node = document.createElement(tag);
    node.textContent = value ?? '—';
    if (className) node.className = className;
    return node;
}

function status(id, message, error = false) {
    const node = $(id);
    node.textContent = message;
    node.classList.toggle('error', error);
}

function options(id, items, all) {
    const select = $(id);
    const previous = select.value;
    select.replaceChildren();
    if (all) select.append(new Option(all, ''));
    for (const [value, label] of items) select.append(new Option(label, value));
    if ([...select.options].some(option => option.value === previous)) select.value = previous;
}

function table(container, headings, rows) {
    const grid = document.createElement('table');
    const head = grid.createTHead().insertRow();
    for (const heading of headings) {
        const cell = text('th', heading);
        cell.scope = 'col';
        head.append(cell);
    }
    const body = grid.createTBody();
    for (const values of rows) {
        const row = body.insertRow();
        for (const value of values) {
            const cell = row.insertCell();
            if (value instanceof HTMLElement) cell.append(value);
            else cell.textContent = value ?? '—';
        }
    }
    container.replaceChildren(grid);
    return body;
}

function action(label, callback) {
    const button = text('button', label);
    button.type = 'button';
    button.addEventListener('click', callback);
    return button;
}

function formatMove(move) {
    return move.map(point => '[' + point.join(',') + ']').join(' → ');
}

function formatTime(seconds, digits = 2) {
    return Number.isFinite(seconds) ? seconds.toFixed(digits) + ' s' : '—';
}

function drawBoard(element, board, interactive = false, lastMove) {
    const fragment = document.createDocumentFragment();
    for (let r = 0; r < 9; r++) {
        for (let c = 0; c < 9; c++) {
            const value = board[r][c];
            const cell = interactive ? document.createElement('button') : document.createElement('div');
            const at = point => point?.[0] === r && point[1] === c;
            cell.className = 'square';
            if (value !== '.') cell.classList.add(value.toLowerCase());
            if (r === 0 || c === 0 || r === 8 || c === 8) cell.classList.add('edge');
            if (r === 4 && c === 4) cell.classList.add('castle');
            if (at(lastMove?.[0])) cell.classList.add('last-from');
            if (at(lastMove?.[1])) cell.classList.add('last-to');
            cell.setAttribute('aria-label', '第' + r + '行第' + c + '列 ' + value);
            if (interactive) {
                cell.type = 'button';
                cell.disabled = humanBusy;
                if (at(selection)) cell.classList.add('selected');
                if (selection && targets.some(move => at(move.slice(2)) &&
                    move[0] === selection[0] && move[1] === selection[1])) cell.classList.add('target');
                cell.addEventListener('click', () => chooseSquare(r, c));
            }
            cell.append(text('small', r + ',' + c));
            if (value !== '.') cell.append(document.createTextNode(value));
            fragment.append(cell);
        }
    }
    element.replaceChildren(fragment);
}

function switchTab(name) {
    document.querySelectorAll('[data-tab]').forEach(button => {
        const active = button.dataset.tab === name;
        button.setAttribute('aria-selected', active);
        button.setAttribute('aria-pressed', active);
    });
    document.querySelectorAll('.tab-panel').forEach(panel => {panel.hidden = panel.id !== 'panel-' + name;});
    if (name === 'history' && !activeRun && $('run-select').value) openRun($('run-select').value);
    if (name === 'stats') refreshData().catch(error => status('service-status', error.message, true));
}

function participantPayload(value) {
    return value === '__human__' ? {kind: 'human'} : {kind: 'bot', version_id: value};
}

function paintHuman() {
    drawBoard($('human-board'), game?.board || initial, Boolean(game?.human_turn && !humanBusy), game?.moves.at(-1)?.move);
    $('start-match').disabled = humanBusy || !versions.length;
    if (!game) return;
    const next = game.finished ? '对局结束 · ' + (resultLabel[game.result] || game.result) : '轮到' + sideLabel[game.turn];
    $('human-turn').textContent = next;
    $('human-status').textContent = (humanBusy && !game.human_turn ? '机器人正在思考… · ' : '') +
        next + ' · 攻方 ' + game.players.attacker + ' 对阵 守方 ' + game.players.defender;
    $('human-game-id').textContent = game.id;
    table($('human-moves'), ['步', '行动方', '走法', '玩家', '用时'], game.moves.map((step, index) => [
        index + 1, sideLabel[step.side], formatMove(step.move), game.players[step.side],
        formatTime(step.elapsed_seconds),
    ]));
    const movesWrap = $('human-moves');
    movesWrap.scrollTop = movesWrap.scrollHeight;
    const latestPly = game.moves.length;
    const latestDecision = latestPly ? (game.decisions || []).findLast(step => step.ply === latestPly) : null;
    renderDecision($('live-decision-panel'), latestDecision, latestPly, latestPly ? '此步没有搜索记录。' : '等待首步走法。');
}

async function updateGame(payload) {
    clearTimeout(gamePollTimer);
    gamePollId = null;
    game = payload;
    selection = null;
    targets = [];
    if (!game.finished && game.human_turn) {
        const options = await api('/api/games/' + encodeURIComponent(game.id) + '/legal-moves');
        targets = options.moves;
    }
    status('human-message', game.message || (game.end_reason && (reasonLabel[game.end_reason] || game.end_reason)) || '');
    paintHuman();
    if (game.finished) {
        await refreshData();
    } else {
        scheduleGameAdvance();
    }
}

function scheduleGameAdvance() {
    clearTimeout(gamePollTimer);
    if (game && !game.finished && !game.human_turn) {
        const currentId = game.id;
        gamePollId = currentId;
        gamePollTimer = setTimeout(() => {
            if (game?.id === currentId && gamePollId === currentId) advanceGame();
        }, 220);
    }
}

async function humanAction(path, payload) {
    if (humanBusy) return;
    clearTimeout(gamePollTimer);
    gamePollId = null;
    humanBusy = true;
    selection = null;
    paintHuman();
    status('human-message', path === '/api/games' ? '正在创建对弈会话…' : '正在更新棋盘…');
    try {
        await updateGame(await api(path, payload));
    } catch (error) {
        status('human-message', error.message, true);
    } finally {
        humanBusy = false;
        paintHuman();
    }
}

async function advanceGame() {
    if (!game || game.finished || game.human_turn || humanBusy) return;
    const activeId = game.id;
    humanBusy = true;
    paintHuman();
    try {
        const updated = await api('/api/games/' + encodeURIComponent(activeId) + '/step', {ply: game.ply});
        if (game?.id !== activeId) return;
        await updateGame(updated);
    } catch (error) {
        clearTimeout(gamePollTimer);
        gamePollId = null;
        status('human-message', '机器人步进失败：' + error.message, true);
    } finally {
        humanBusy = false;
        paintHuman();
    }
}

function chooseSquare(row, column) {
    if (!game || game.finished || humanBusy || !game.human_turn) return;
    const move = targets.find(item => selection && item[0] === selection[0] && item[1] === selection[1] &&
        item[2] === row && item[3] === column);
    if (move) {
        humanAction('/api/games/' + game.id + '/step', {ply: game.ply, move: [move.slice(0, 2), move.slice(2)]});
        return;
    }
    if (targets.some(item => item[0] === row && item[1] === column)) {
        selection = [row, column];
        drawBoard($('human-board'), game.board, true, game.moves.at(-1)?.move);
        status('human-message', '请选择高亮的落点。');
    } else {
        status('human-message', selection ? '该格不是合法落点。' : '请选择一枚能移动的己方棋子。', true);
    }
}

function batchSettings() {
    const count = $('batch-count').valueAsNumber;
    const seed = $('batch-seed').valueAsNumber;
    if (!Number.isInteger(count) || count < 1 || count > 100 || !Number.isSafeInteger(seed) ||
        seed < 0 || seed > 4294967195) throw new Error('局数须为 1–100，种子须为 0–4294967195 的整数。');
    return {games_per_pair: count, seed};
}

function selectedPool() {
    return [...$('version-pool').querySelectorAll('input:checked')].map(input => input.value);
}

function updateBatchEstimate() {
    const n = selectedPool().length;
    const count = $('batch-count').valueAsNumber || 0;
    $('start-pool').disabled = n < 2 || n > 10;
    $('batch-estimate').textContent = n < 2 ? '至少选择两个版本。' :
        '循环赛预计 ' + (n * (n - 1) * count) + ' 局，每对版本交换攻守。';
}

async function startBatch(mode) {
    try {
        const payload = batchSettings();
        if (mode === 'pool') payload.pool = selectedPool();
        else Object.assign(payload, {
            attacker: $('batch-attacker').value, defender: $('batch-defender').value,
            swap_roles: mode !== 'single',
        });
        if (mode === 'single') Object.assign(payload, {games_per_pair: 1, watch_live: true});
        const created = await api('/api/batches', payload);
        await refreshData();
        selectBatch(created.id);
    } catch (error) {
        status('batch-status', error.message, true);
    }
}

function renderBatch() {
    $('live-match').hidden = !batch?.live;
    if (batch?.live) {
        const {board, step} = batch.live;
        const move = step ? [step.chosen_move.slice(0, 2), step.chosen_move.slice(2)] : undefined;
        $('live-step').textContent = step ? '第 ' + step.ply + ' 步 · ' + sideLabel[step.side] +
            ' · ' + formatMove(move) + ' · ' + formatTime(step.elapsed_seconds) : '初始局面';
        drawBoard($('live-board'), board, false, move);
    }
    if (!batch) {
        status('batch-status', '从上方启动对局或选择历史批次。');
        $('cancel-batch').disabled = true;
        $('resume-batch').disabled = true;
        $('batch-progress').style.width = '0%';
        $('batch-progress').parentElement.setAttribute('aria-valuenow', 0);
        $('batch-results').replaceChildren();
        return;
    }
    const pct = batch.total_games ? Math.round(100 * batch.completed_games / batch.total_games) : 0;
    $('batch-progress').style.width = pct + '%';
    $('batch-progress').parentElement.setAttribute('aria-valuenow', pct);
    status('batch-status', batchLabel[batch.status] + ' · ' + batch.completed_games + '/' + batch.total_games + ' 局' +
        (batch.error ? ' · ' + batch.error : ''), batch.status === 'failed');
    $('cancel-batch').disabled = !['queued', 'running'].includes(batch.status) || Boolean(batch.cancel_requested);
    $('resume-batch').disabled = !['interrupted', 'cancelled', 'failed'].includes(batch.status);
    const recent = (batch.results || []).slice(-50).reverse();
    table($('batch-results'), ['最近 50 局', '攻击方', '防守方', '结果', '结束原因'], recent.map(run => [
        action(run.id, () => {switchTab('history'); openRun(run.id);}), run.attacker, run.defender,
        resultLabel[run.result], reasonLabel[run.end_reason] || run.end_reason,
    ]));
}

async function selectBatch(id) {
    clearTimeout(pollTimer);
    const request = ++batchRequest;
    if (!id) {
        batch = null;
        renderBatch();
        return;
    }
    $('batch-select').value = id;
    try {
        const latest = await api('/api/batches/' + encodeURIComponent(id));
        if (request !== batchRequest) return;
        batch = latest;
        renderBatch();
        if (['queued', 'running'].includes(batch.status)) {
            pollTimer = setTimeout(() => selectBatch(id), batch.live ? 700 : 1200);
        } else {
            await refreshData();
        }
    } catch (error) {
        status('batch-status', error.message, true);
    }
}

function filteredRuns() {
    const source = $('stats-source').value, batchId = $('stats-batch').value;
    const version = $('stats-version').value, opponent = $('stats-opponent').value;
    return runs.filter(row => (source === 'all' || row.source === source) &&
        (!batchId || row.batch_id === batchId) &&
        sides.some((side, index) => (!version || row[side] === version) &&
            (!opponent || row[sides[1 - index]] === opponent)));
}

function renderStats() {
    const filtered = filteredRuns();
    const completed = filtered.filter(run => outcomes.includes(run.result));
    $('metric-games').textContent = completed.length;
    $('metric-draws').textContent = completed.filter(run => run.result === 'draw').length;
    $('metric-errors').textContent = ['timeout', 'illegal_move', 'exception']
        .map(key => filtered.filter(run => run[key]).length).join(' / ');
    const completeTimes = completed.filter(run => sides.every(side => Number.isFinite(run[side + '_elapsed_seconds'])));
    const average = completeTimes.length ? completeTimes.reduce((sum, run) =>
        sum + run.attacker_elapsed_seconds + run.defender_elapsed_seconds, 0) / completeTimes.length : null;
    $('metric-time').textContent = formatTime(average, 1);
    const versionFilter = $('stats-version').value, opponent = $('stats-opponent').value;
    const ids = new Set(versions.map(version => version.id));
    const summary = [];
    const chart = $('time-stats');
    chart.replaceChildren();
    for (const id of ids) {
        if (versionFilter && versionFilter !== id) continue;
        const slots = sides.map((side, index) => {
            const sample = completed.filter(run => run[side] === id && (!opponent || run[sides[1 - index]] === opponent));
            const w = sample.filter(run => run.result === side + '_win').length;
            const d = sample.filter(run => run.result === 'draw').length;
            const values = sample.map(run => run[side + '_elapsed_seconds']).filter(Number.isFinite).sort((a, b) => a - b);
            if (values.length) {
                const avg = values.reduce((sum, value) => sum + value, 0) / values.length;
                const p95 = values[Math.ceil(.95 * values.length) - 1];
                const row = text('div', '', 'bar-row');
                const track = text('div', '', 'track'), fill = text('div', '', 'fill');
                fill.style.width = Math.min(100, p95 / 60 * 100) + '%';
                track.append(fill);
                row.append(text('span', id + ' · ' + sideLabel[side]), track,
                    text('span', '均值 ' + avg.toFixed(1) + ' · P95 ' + p95.toFixed(1) + ' · n=' + values.length));
                chart.append(row);
            }
            return [w + '/' + d + '/' + (sample.length - w - d),
                sample.length ? (100 * (w + .5 * d) / sample.length).toFixed(1) + '%' : '—', sample.length];
        });
        summary.push([id, ...slots[0].slice(0, 2), ...slots[1].slice(0, 2), slots[0][2] + slots[1][2]]);
    }
    table($('version-stats'), ['版本', '攻方 胜/和/负', '攻方得分率', '守方 胜/和/负', '守方得分率', '执棋场次'], summary);
    if (!chart.children.length) chart.append(text('p', '当前筛选没有可用的完整对局用时。', 'empty'));
}

function exportData() {
    const fields = ['id', 'date', 'source', 'batch_id', 'seed', 'attacker', 'defender', 'result', 'end_reason',
        'attacker_elapsed_seconds', 'defender_elapsed_seconds', 'plies', 'timeout', 'illegal_move', 'exception'];
    const quote = value => {
        let field = String(value ?? '');
        if (/^[=+@\-]/.test(field) && typeof value === 'string') field = "'" + field;
        return '"' + field.replaceAll('"', '""') + '"';
    };
    const csv = [fields, ...filteredRuns().map(run => fields.map(field => run[field]))]
        .map(row => row.map(quote).join(',')).join('\r\n');
    const url = URL.createObjectURL(new Blob(['\ufeff' + csv], {type: 'text/csv;charset=utf-8'}));
    const link = document.createElement('a');
    link.href = url;
    link.download = 'tablut-observations.csv';
    link.click();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
}

function renderHistory() {
    options('run-select', runs.map(run => [run.id, run.id + ' · ' + (resultLabel[run.result] || '未知')]));
    table($('history-list'), ['对局 · 最近 100 场', '攻击方', '防守方', '结果', '已走步数'],
        runs.slice(0, 100).map(run => [action(run.id, () => openRun(run.id)), run.attacker, run.defender,
            resultLabel[run.result] || '未知', run.plies]));
}

async function openRun(id) {
    if (!id) return;
    const request = ++replayRequest;
    try {
        const run = await api('/api/runs/' + encodeURIComponent(id));
        if (request !== replayRequest) return;
        const decisions = run.decisions || [];
        decisionsByPly = new Map(decisions.map(step => [step.ply, step]));
        run.moves ??= decisions.map(step => ({
            side: step.side, kind: 'bot', move: [step.chosen_move.slice(0, 2), step.chosen_move.slice(2)],
        }));
        activeRun = run;
        $('run-select').value = id;
        const link = $('run-file');
        link.hidden = false;
        link.href = '/api/runs/' + encodeURIComponent(id);
        link.textContent = '打开 JSON';
        $('replay-range').max = run.moves.length;
        const rows = table($('replay-move-list'), ['步', '行动方', '走法', '算法'], run.moves.map((step, index) => [
            action(index + 1, () => showPly(index + 1)), sideLabel[step.side], formatMove(step.move),
            decisionsByPly.get(index + 1)?.algorithm || (step.kind === 'human' ? '人类' : '—'),
        ]));
        for (const [index, row] of [...rows.rows].entries()) row.dataset.ply = index + 1;
        showPly(run.moves.length ? 1 : 0);
    } catch (error) {
        status('replay-summary', error.message, true);
    }
}

function showPly(index) {
    if (!activeRun) return;
    ply = Math.min(activeRun.moves.length, Math.max(0, index));
    const move = activeRun.moves[ply - 1], board = activeRun.boards?.[ply];
    $('replay-range').value = ply;
    $('replay-range').disabled = !activeRun.moves.length;
    $('prev-ply').disabled = ply === 0;
    $('next-ply').disabled = ply === activeRun.moves.length;
    if (board) drawBoard($('replay-board'), board, false, move?.move);
    else $('replay-board').replaceChildren();
    const reason = reasonLabel[activeRun.end_reason] || activeRun.end_reason;
    const details = [activeRun.experiment_id, resultLabel[activeRun.result], reason, move ?
        '第 ' + ply + '/' + activeRun.moves.length + ' 步 · ' + sideLabel[move.side] + ' · ' + formatMove(move.move) :
        board ? '初始局面' : '仅存整局摘要'];
    status('replay-summary', details.filter(Boolean).join(' · '));
    $('replay-move-list').querySelectorAll('[data-ply]').forEach(row => row.classList.toggle('active', +row.dataset.ply === ply));
    showDecision(decisionsByPly.get(ply));
}

function renderDecision(panel, decision, stepPly, emptyMessage) {
    panel.replaceChildren();
    if (!decision?.algorithm) {
        panel.append(text('p', emptyMessage || (stepPly ? '此步没有搜索记录。' : '选择一步查看机器人决策。'), 'empty'));
        return;
    }
    const mcts = decision.algorithm === 'MCTS';
    const evidence = mcts ? (decision.simulations ?? '—') + ' 次模拟' :
        '完成深度 ' + (decision.completed_depth ?? '—') + ' · 节点 ' + (decision.nodes ?? '—') +
        ' · 根分数 ' + (decision.score ?? '—');
    panel.append(text('h3', '第 ' + stepPly + ' 步选步记录 · ' + decision.algorithm));
    panel.append(text('p', evidence + ' · 本步 ' + formatTime(decision.elapsed_seconds) +
        ' · 预算余额 ' + formatTime(decision.observer_remaining_seconds ?? decision.remaining_seconds), 'file-note'));
    if (decision.fallback_used) panel.append(text('p', '使用备用走法 ' + (decision.fallback_reason || ''), 'file-note'));
    for (const candidate of decision.candidates || []) {
        const chosen = candidate.move.join(',') === decision.chosen_move?.join(',');
        const metric = mcts ? candidate.visits + ' 次访问 · 平均回报 ' +
            (Number.isFinite(candidate.attacker_win_rate) ? candidate.attacker_win_rate.toFixed(3) : '—') :
            '搜索返回分数 ' + (candidate.score ?? '—');
        const row = text('div', '', chosen ? 'candidate chosen' : 'candidate');
        row.append(text('span', formatMove([candidate.move.slice(0, 2), candidate.move.slice(2)]) + (chosen ? ' · 选中' : '')),
            text('small', metric));
        panel.append(row);
    }
}

function showDecision(decision) {
    renderDecision($('decision-panel'), decision, ply);
}

async function refreshData() {
    [runs, batches] = await Promise.all([api('/api/runs'), api('/api/batches')]);
    const choices = batches.map(item => [item.id, item.id + ' · ' + batchLabel[item.status]]);
    options('batch-select', choices, '选择批次');
    options('stats-batch', choices, '全部批次');
    const opponents = [...new Set(runs.flatMap(run => sides.map(side => run[side])).filter(Boolean))].sort();
    options('stats-opponent', opponents.map(id => [id, id]), '全部对手');
    renderHistory();
    renderStats();
}

async function init() {
    const [health, available] = await Promise.all([api('/api/health'), api('/api/versions')]);
    versions = available;
    status('service-status', '本地服务 · Python ' + health.python);
    const entries = versions.map(version => [version.id, version.name]);
    const participants = [...entries, ['__human__', '人类']];
    for (const id of ['play-first', 'play-second']) options(id, participants);
    for (const id of ['batch-attacker', 'batch-defender']) options(id, entries);
    options('stats-version', entries, '全部版本');
    const current = versions.find(version => version.current) || versions.at(-1);
    const secondBot = versions.find(version => version.id !== current?.id && version.id.startsWith('v0'))
        || versions.find(version => version.id !== current?.id && version.id !== 'random')
        || versions.find(version => version.id !== current?.id)
        || current;
    if (current) {
        $('play-first').value = current.id;
        $('play-second').value = secondBot.id;
        $('batch-attacker').value = current.id;
        $('batch-defender').value = secondBot.id;
    }
    for (const version of versions) {
        const label = document.createElement('label'), check = document.createElement('input');
        check.type = 'checkbox';
        check.value = version.id;
        label.append(check, document.createTextNode(version.id));
        $('version-pool').append(label);
    }
    paintHuman();
    updateBatchEstimate();
    await refreshData();
    if (runs.some(run => run.id === 'B-04')) $('run-select').value = 'B-04';
}

document.querySelectorAll('[data-tab]').forEach(button => button.addEventListener('click', () => switchTab(button.dataset.tab)));
$('start-match').addEventListener('click', () => humanAction('/api/games', {
    first: participantPayload($('play-first').value),
    second: participantPayload($('play-second').value),
    first_side: $('first-side').value,
}));
$('start-single').addEventListener('click', () => startBatch('single'));
$('start-batch').addEventListener('click', () => startBatch('pair'));
$('start-pool').addEventListener('click', () => startBatch('pool'));
$('batch-count').addEventListener('input', updateBatchEstimate);
$('version-pool').addEventListener('change', updateBatchEstimate);
$('batch-select').addEventListener('change', event => selectBatch(event.target.value));
for (const [id, operation] of [['cancel-batch', 'cancel'], ['resume-batch', 'resume']]) {
    $(id).addEventListener('click', async () => {
        if (!batch) return;
        const id = batch.id;
        try {
            await api('/api/batches/' + encodeURIComponent(id) + '/' + operation, {});
            await selectBatch(id);
        } catch (error) {
            status('batch-status', error.message, true);
        }
    });
}
for (const id of ['stats-source', 'stats-batch', 'stats-version', 'stats-opponent']) $(id).addEventListener('change', renderStats);
$('refresh-stats').addEventListener('click', () => refreshData().catch(error => status('service-status', error.message, true)));
$('export-data').addEventListener('click', exportData);
$('open-run').addEventListener('click', () => openRun($('run-select').value));
$('replay-range').addEventListener('input', event => showPly(+event.target.value));
$('prev-ply').addEventListener('click', () => showPly(ply - 1));
$('next-ply').addEventListener('click', () => showPly(ply + 1));

init().catch(error => {
    status('service-status', '服务连接失败');
    status('human-message', '请从本地服务打开实验台。' + error.message, true);
});
