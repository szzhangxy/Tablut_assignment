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
let batch, pollTimer, batchRequest = 0, batchBusy = false;
let device = null;
let deviceState = 'loading';
let buildMismatch = null;
const BUILD = '2026-12-04-decision-scores';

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
    if (name === 'batch') {
        refreshData()
            .then(() => (batch ? selectBatch(batch.id) : renderBatch()))
            .catch(error => status('batch-status', error.message, true));
    }
}

function participantPayload(value) {
    return value === '__human__' ? {kind: 'human'} : {kind: 'bot', version_id: value};
}

function paintHuman() {
    drawBoard($('human-board'), game?.board || initial, Boolean(game?.human_turn && !humanBusy), game?.moves.at(-1)?.move);
    $('start-match').disabled = humanBusy || !versions.length;
    if (!game) {
        if (!versions.length) status('human-status', '版本列表不可用：请到「批量测试」页点“刷新版本”重试。', true);
        return;
    }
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

function selectedPool() {
    return [...$('version-pool').querySelectorAll('input:checked')].map(input => input.value);
}

function buildPrefix() {
    if (!buildMismatch) return '';
    return '页面与脚本版本不一致（页面 ' + buildMismatch.page + ' / 脚本 ' + buildMismatch.script +
        '），请 Ctrl+F5 强制刷新。';
}

function checkBuild() {
    const declared = document.querySelector('meta[name="observer-build"]')?.content;
    if (declared && declared !== BUILD) {
        buildMismatch = {page: declared, script: BUILD};
        status('service-status', '页面与脚本版本不一致，请 Ctrl+F5 强制刷新', true);
    }
}

function populateVersionSelects() {
    const previous = {
        'play-first': $('play-first').value, 'play-second': $('play-second').value,
        'batch-attacker': $('batch-attacker').value, 'batch-defender': $('batch-defender').value,
    };
    const checked = new Set(selectedPool());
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
    const assign = (id, fallback) => {
        const select = $(id);
        if (previous[id] && [...select.options].some(option => option.value === previous[id])) select.value = previous[id];
        else if (fallback) select.value = fallback.id;
    };
    if (current) {
        assign('play-first', current);
        assign('batch-attacker', current);
        assign('play-second', secondBot);
        assign('batch-defender', secondBot);
    }
    const pool = $('version-pool');
    pool.replaceChildren();
    for (const version of versions) {
        const label = document.createElement('label'), check = document.createElement('input');
        check.type = 'checkbox';
        check.value = version.id;
        check.checked = checked.has(version.id);
        label.append(check, document.createTextNode(version.id));
        pool.append(label);
    }
}

async function loadVersions() {
    try {
        versions = await api('/api/versions');
        populateVersionSelects();
        updateBatchEstimate();
        const detail = versions.length
            ? '版本列表：' + versions.length + ' 个可用版本。'
            : '未发现可用版本：请检查 bots/versions 与 manifest.json。';
        status('version-status', buildPrefix() + detail, !versions.length || Boolean(buildMismatch));
        return versions.length > 0;
    } catch (error) {
        versions = [];
        populateVersionSelects();
        for (const id of ['start-batch', 'start-single', 'start-pool', 'start-match']) $(id).disabled = true;
        $('batch-estimate').textContent = '版本列表不可用，无法创建批次。';
        status('pair-estimate', '版本列表不可用，无法创建批次。', true);
        status('version-status', buildPrefix() + '版本列表刷新失败：' + error.message + '。请点“刷新版本”重试。', true);
        paintHuman();
        return false;
    }
}

function workerPlan(totalGames) {
    const workers = device?.workers;
    const raw = $('batch-workers').value;
    const auto = raw === 'auto';
    if (!workers) return {auto, requested: auto ? 'auto' : Number(raw), effective: null, known: false};
    const limit = workers.limit ?? 8;
    let effective = auto ? (workers.auto ?? 1) : Math.min(limit, Math.max(1, Number(raw)));
    if (Number.isInteger(totalGames) && totalGames > 0) effective = Math.min(effective, totalGames);
    return {auto, requested: auto ? 'auto' : Number(raw), effective: Math.max(1, effective), known: true};
}

function workerText(plan) {
    return plan.known
        ? '实际并发 ' + plan.effective + ' 个 worker' + (plan.auto ? '（自动）' : '（手动）')
        : '旧服务版本：并发由服务端决定，重启服务后才能选择并行游戏数';
}

function workerLabel(workers) {
    if (!workers) return '并发未知（旧记录或旧服务）';
    const requested = workers.requested === 'auto' ? '自动' : workers.requested;
    return '并发 请求 ' + requested + ' / 实际 ' + (workers.effective ?? '—');
}

function renderDevice() {
    const execution = device?.execution;
    if (deviceState === 'loading') {
        $('device-model').textContent = '正在读取运行时能力…';
        $('device-gpu').textContent = '正在读取…';
        $('device-note').textContent = '';
        return;
    }
    if (deviceState === 'legacy') {
        $('device-model').textContent = '未知（旧服务未提供 workers/execution）';
        $('device-gpu').textContent = '旧服务版本，请重启服务以启用并行调度';
        $('device-note').textContent =
            '当前 /api/health 只返回 ok/python/root：旧服务版本，请重启服务以启用并行调度。' +
            '重启并刷新本页后，这里会显示 CPU 多进程并发数、可选并行游戏数与设备说明。';
        $('batch-workers').disabled = true;
        $('batch-workers').title = '旧服务版本不支持并行游戏数，请重启服务。';
        return;
    }
    if (!execution) {
        $('device-model').textContent = '不可用（服务未连接）';
        $('device-gpu').textContent = '不可用';
        $('device-note').textContent = '无法读取 /api/health：请确认本地服务仍在运行，然后刷新本页。';
        $('batch-workers').disabled = true;
        return;
    }
    const limit = device.workers?.limit ?? 8;
    $('batch-workers').disabled = false;
    $('batch-workers').title = '';
    $('device-model').textContent = execution.concurrency === 'multiprocess'
        ? 'CPU 多进程 · 每局一个独立 Python 进程（本地线程只等待子进程）· 上限 ' + limit + ' 个 worker'
        : 'CPU 串行';
    $('device-gpu').textContent = execution.gpu_usable
        ? 'GPU（当前 bot 已声明使用）'
        : 'CPU · 当前 bot 不使用 GPU';
    const cuda = execution.cuda || {};
    const cudaNote = cuda.course_supported
        ? '课程评测环境支持 CUDA（如 torch 2.5.1+cu121），GPU 执行按 bot 声明再接入。'
        : '';
    $('device-note').textContent = execution.note + ' ' + cudaNote;
}

function batchFormState() {
    const count = $('batch-count').valueAsNumber;
    const seed = $('batch-seed').valueAsNumber;
    const countOk = Number.isInteger(count) && count >= 1 && count <= 100;
    const seedOk = Number.isSafeInteger(seed) && seed >= 0 && seed <= 4294967195;
    const known = new Set(versions.map(version => version.id));
    const attacker = $('batch-attacker').value, defender = $('batch-defender').value;
    const pool = selectedPool();
    return {
        count, seed, countOk, seedOk, known, attacker, defender, pool,
        sameModel: attacker === defender,
        swap: $('batch-swap').checked,
        pairOk: countOk && seedOk && known.has(attacker) && known.has(defender),
        singleOk: seedOk && known.has(attacker) && known.has(defender),
        poolOk: countOk && seedOk && pool.length >= 2 && pool.length <= 10 && new Set(pool).size === pool.length,
    };
}

function updateBatchEstimate() {
    const state = batchFormState();
    $('start-batch').disabled = batchBusy || !state.pairOk;
    $('start-single').disabled = batchBusy || !state.singleOk;
    $('start-pool').disabled = batchBusy || !state.poolOk;
    // The server only adds the swapped game when attacker != defender, so the switch
    // has no effect for a mirror match: disable it instead of pretending otherwise.
    $('batch-swap').disabled = state.sameModel;
    $('batch-swap-label').textContent = state.sameModel ? '换边（同模型不适用）' : '换边';
    $('batch-swap').title = state.sameModel ? '同模型对弈：每个种子 1 局，换边不适用。' : '';
    const problem = !state.countOk ? '种子数量须为 1–100 的整数。'
        : !state.seedOk ? '起始种子须为 0–4294967195 的整数。'
        : !state.known.has(state.attacker) || !state.known.has(state.defender) ? '请选择两个可用版本。' : '';
    if (problem) {
        status('pair-estimate', problem, true);
        for (const id of ['estimate-seeds', 'estimate-per-seed', 'estimate-total']) $(id).textContent = '—';
    } else {
        const perSeed = state.sameModel ? 1 : state.swap ? 2 : 1;
        const total = state.count * perSeed;
        $('estimate-seeds').textContent = state.count;
        $('estimate-per-seed').textContent = perSeed;
        $('estimate-total').textContent = total;
        const rule = state.sameModel
            ? '同模型 ' + state.attacker + '：每个种子 1 局，不换边'
            : state.swap ? '不同模型：每个种子攻守各 1 局（换边）'
            : '不同模型：每个种子 1 局（不换边）';
        status('pair-estimate', '总计 ' + total + ' 局 = ' + state.count + ' 个种子 × 每个种子 ' + perSeed +
            ' 局 · ' + rule + ' · ' + workerText(workerPlan(total)) + '。');
    }
    const n = state.pool.length, count = state.countOk ? state.count : 0;
    const poolTotal = n * (n - 1) * count;
    $('batch-estimate').textContent = !state.countOk ? '种子数量须为 1–100 的整数。'
        : n < 2 ? '至少选择两个版本。'
        : n > 10 ? '最多选择十个版本。'
        : '循环赛预计 ' + poolTotal + ' 局（每对版本每个种子攻守各 1 局）· ' +
            workerText(workerPlan(poolTotal)) + '。';
    renderDevice();
}

function requireVersion(id, label) {
    const value = $(id).value;
    if (!versions.some(version => version.id === value)) throw new Error(label + '必须选择一个可用版本。');
    return value;
}

function workerPayload() {
    const raw = $('batch-workers').value;
    return raw === 'auto' ? 'auto' : Number(raw);
}

function pairPayload() {
    const state = batchFormState();
    if (!state.countOk) throw new Error('种子数量须为 1–100 的整数。');
    if (!state.seedOk) throw new Error('起始种子须为 0–4294967195 的整数。');
    const attacker = requireVersion('batch-attacker', '版本甲'), defender = requireVersion('batch-defender', '版本乙');
    // Mirror matches are allowed: the server only adds the swapped game when the two
    // sides differ, so one game per seed is exactly what this payload asks for.
    return {attacker, defender, games_per_pair: state.count, seed: state.seed,
        swap_roles: !state.sameModel && state.swap, workers: workerPayload()};
}

function poolPayload() {
    const state = batchFormState();
    if (!state.countOk) throw new Error('种子数量须为 1–100 的整数。');
    if (!state.seedOk) throw new Error('起始种子须为 0–4294967195 的整数。');
    if (state.pool.length < 2 || state.pool.length > 10) throw new Error('循环赛须选择 2–10 个版本。');
    return {pool: state.pool, games_per_pair: state.count, seed: state.seed, workers: workerPayload()};
}

function singlePayload() {
    const state = batchFormState();
    if (!state.seedOk) throw new Error('起始种子须为 0–4294967195 的整数。');
    const attacker = requireVersion('batch-attacker', '版本甲'), defender = requireVersion('batch-defender', '版本乙');
    return {attacker, defender, games_per_pair: 1, seed: state.seed, swap_roles: false,
        watch_live: true, workers: 1};
}

async function startBatch(mode) {
    if (batchBusy) return;
    let payload;
    try {
        payload = mode === 'pool' ? poolPayload() : mode === 'single' ? singlePayload() : pairPayload();
    } catch (error) {
        status('batch-submit', error.message, true);
        return;
    }
    batchBusy = true;
    status('batch-submit', '正在提交批次…');
    $('batch-launch').setAttribute('aria-busy', 'true');
    updateBatchEstimate();
    try {
        const created = await api('/api/batches', payload);
        status('batch-submit', '已提交 ' + created.id + '，共 ' + created.total_games + ' 局。');
        await refreshData();
        await selectBatch(created.id);
    } catch (error) {
        status('batch-submit', error.message, true);
    } finally {
        batchBusy = false;
        $('batch-launch').setAttribute('aria-busy', 'false');
        updateBatchEstimate();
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
    const pct = batch.total_games ? Math.min(100, Math.round(100 * batch.completed_games / batch.total_games)) : 0;
    $('batch-progress').style.width = pct + '%';
    $('batch-progress').parentElement.setAttribute('aria-valuenow', pct);
    status('batch-status', batchLabel[batch.status] + ' · ' + batch.completed_games + '/' + batch.total_games + ' 局' +
        ' · ' + workerLabel(batch.workers) + (batch.error ? ' · ' + batch.error : ''), batch.status === 'failed');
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

const samplingReason = {
    disabled: '已关闭',
    shallow: '搜索深度不足',
    no_score: '没有可用的搜索分数',
    mate: '搜索已判定胜负',
    late: '已过开局抽样范围',
    pool: '整局剩余预算不足',
    no_time: '本步剩余时间不足',
    unbalanced: '局面超出抽样范围',
    research_timeout: '复搜未在时限内完成',
    research_raised_best: '复搜结果超出原搜索上界',
    check_timeout: '战术检查未在时限内完成',
    best_unsafe: '搜索首选未通过抽样安全筛选',
    single_candidate: '通过筛选的候选只有一步',
    sampling_exception: '抽样过程发生异常',
};

function decisionMoveKey(move) {
    if (!Array.isArray(move)) return '';
    const squares = move.flat();
    return squares.length === 4 && squares.every(n => Number.isInteger(n) && n >= 0 && n < 9)
        ? squares.join(',') : '';
}

function decisionMoveLabel(key) {
    const squares = key.split(',');
    return formatMove([squares.slice(0, 2), squares.slice(2)]);
}

function candidateScore(score, bound) {
    if (!Number.isFinite(score)) return '分数未记录';
    if (bound === 'EXACT') return '= ' + score + ' · 精确分';
    if (bound === 'UPPER') return '≤ ' + score + ' · 上界';
    if (bound === 'LOWER') return '≥ ' + score + ' · 下界';
    return score + ' · 分数性质未记录';
}

function decisionCandidates(decision, sampling) {
    const rows = new Map();
    for (const [kind, items] of Object.entries({
        search: decision.candidates,
        research: sampling?.researched,
        safety: sampling?.pool,
        sample: sampling?.sample_pool,
    })) {
        for (const item of items || []) {
            const key = decisionMoveKey(item.move);
            if (!key) continue;
            if (!rows.has(key)) rows.set(key, {});
            rows.get(key)[kind] = item;
        }
    }
    return rows;
}

function renderDecision(panel, decision, stepPly, emptyMessage) {
    panel.replaceChildren();
    if (!decision?.algorithm) {
        panel.append(text('p', emptyMessage || (stepPly ? '此步没有搜索记录。' : '选择一步查看机器人决策。'), 'empty'));
        return;
    }
    const mcts = decision.algorithm === 'MCTS';
    const first = decision.candidates?.[0];
    const bestKey = !mcts && first?.bound === 'EXACT' && Number.isFinite(decision.score) &&
        first.score === decision.score ? decisionMoveKey(first.move) : '';
    const evidence = mcts ? (decision.simulations ?? '—') + ' 次模拟' :
        '完成深度 ' + (decision.completed_depth ?? '—') + ' · 节点 ' + (decision.nodes ?? '—') +
        (bestKey ? ' · 搜索首选分数 ' : ' · 根分数 ') + (decision.score ?? '—');
    panel.append(text('h3', '第 ' + stepPly + ' 步选步记录 · ' + decision.algorithm));
    panel.append(text('p', evidence + ' · 本步 ' + formatTime(decision.elapsed_seconds) +
        ' · 预算余额 ' + formatTime(decision.observer_remaining_seconds ?? decision.remaining_seconds), 'file-note'));
    const chosenKey = decisionMoveKey(decision.chosen_move);
    if (chosenKey) {
        panel.append(text('p', '实际落子 ' + decisionMoveLabel(chosenKey), 'decision-actual'));
    }
    if (decision.fallback_used) panel.append(text('p', '使用备用走法 ' + (decision.fallback_reason || ''), 'file-note'));

    const sampling = mcts ? null : decision.root_sampling;
    const applied = sampling?.applied === true;
    const candidates = decisionCandidates(decision, sampling);
    const totalWeight = applied ? [...candidates.values()].reduce((total, {sample}) =>
        total + (Number.isFinite(sample?.weight) && sample.weight > 0 ? sample.weight : 0), 0) : 0;
    if (sampling) {
        const reason = Object.hasOwn(samplingReason, sampling.reason)
            ? samplingReason[sampling.reason] : '原因未记录';
        const detail = applied
            ? '本步按权重抽样。百分比是根据记录的权重计算的落子概率。'
            : '本步未抽样 · ' + reason;
        panel.append(text('p', detail, 'file-note'));
    }
    if (candidates.size && !mcts) {
        const searches = [...candidates.values()].flatMap(({search, research}) =>
            [search, research].filter(Boolean));
        if (searches.some(candidate => ['UPPER', 'LOWER'].includes(candidate.bound))) {
            panel.append(text('p', '带 ≤ 或 ≥ 的数字只限定分数范围。相同的上界可能对应不同的实际分数。', 'hint'));
        }
        if (searches.some(candidate => Number.isFinite(candidate.score) &&
            !['EXACT', 'UPPER', 'LOWER'].includes(candidate.bound))) {
            panel.append(text('p', '旧记录缺少分数性质，无法判断相同数字是否代表同分。', 'hint'));
        }
    }
    for (const [key, {search, research, safety, sample}] of candidates) {
        const chosen = key === chosenKey;
        const metrics = text('div', '', 'candidate-metrics');
        if (mcts) {
            metrics.append(text('small', (search.visits ?? '—') + ' 次访问 · 平均回报 ' +
                (Number.isFinite(search.attacker_win_rate) ? search.attacker_win_rate.toFixed(3) : '—')));
        } else {
            if (search) metrics.append(text('small', '搜索 ' + candidateScore(search.score, search.bound),
                search.bound === 'EXACT' ? 'candidate-exact' : ''));
            if (research) metrics.append(text('small', '复搜 ' + candidateScore(research.value, research.bound),
                research.bound === 'EXACT' ? 'candidate-exact' : ''));
            if (totalWeight && Number.isFinite(sample?.weight) && sample.weight >= 0) {
                const percent = 100 * sample.weight / totalWeight;
                const label = percent > 0 && percent < 0.1 ? '<0.1%' : percent.toFixed(1) + '%';
                metrics.append(text('small', '抽样概率 ' + label, 'candidate-probability'));
            } else if (safety?.repeat) {
                metrics.append(text('small', '会立即重复局面，未入抽样池'));
            } else if (safety?.safe === false) {
                metrics.append(text('small', '未通过抽样安全筛选'));
            } else if (!search && !research && Number.isFinite(safety?.score)) {
                metrics.append(text('small', '筛选分数 ' + safety.score));
            }
        }
        const row = text('div', '', chosen ? 'candidate chosen' : 'candidate');
        const label = [decisionMoveLabel(key), key === bestKey && '搜索首选', chosen && '实际落子'];
        row.append(text('span', label.filter(Boolean).join(' · '), 'candidate-move'), metrics);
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

async function healthProbe() {
    // Never leave the device card spinning: a silent service must time out visibly.
    let timer;
    try {
        return await Promise.race([
            api('/api/health'),
            new Promise((resolve, reject) => {
                timer = setTimeout(() => reject(new Error('健康检查超时（6 秒）')), 6000);
            }),
        ]);
    } finally {
        clearTimeout(timer);
    }
}

async function init() {
    checkBuild();
    try {
        const health = await healthProbe();
        const hasCapacity = Boolean(health.workers && health.execution);
        device = {
            workers: health.workers || null,
            execution: health.execution || null,
            cpu_count: Number.isInteger(health.cpu_count) ? health.cpu_count : null,
        };
        deviceState = hasCapacity ? 'ok' : 'legacy';
        status('service-status', hasCapacity
            ? '本地服务 · Python ' + health.python
            : '旧服务版本，请重启服务以启用并行调度', !hasCapacity);
    } catch (error) {
        deviceState = 'error';
        device = null;
        status('service-status', '服务连接失败：' + error.message, true);
    }
    renderDevice();
    await loadVersions();
    paintHuman();
    try {
        await refreshData();
    } catch (error) {
        status('batch-status', '批次与对局列表刷新失败：' + error.message, true);
    }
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
$('goto-batch').addEventListener('click', () => switchTab('batch'));
$('goto-batch-inline').addEventListener('click', () => switchTab('batch'));
$('refresh-versions').addEventListener('click', async () => {
    status('version-status', '正在刷新版本列表…');
    await loadVersions();
});
$('batch-workers').addEventListener('change', updateBatchEstimate);
$('batch-count').addEventListener('input', updateBatchEstimate);
$('batch-seed').addEventListener('input', updateBatchEstimate);
$('batch-swap').addEventListener('change', updateBatchEstimate);
$('batch-attacker').addEventListener('change', updateBatchEstimate);
$('batch-defender').addEventListener('change', updateBatchEstimate);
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
    status('service-status', '实验台初始化失败：' + error.message, true);
    status('version-status', '实验台初始化失败：' + error.message + '。请刷新页面或检查服务终端。', true);
    status('human-message', '请从本地服务打开实验台。' + error.message, true);
});
