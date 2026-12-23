import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import test from 'node:test'
import { Comment, compile } from 'vue'
import { parse } from 'vue/compiler-sfc'

// 编译首页真实巡检卡片，忽略组件内部实现，仅检查传入的文案和按钮。
const source = readFileSync(new URL('../src/views/Home.vue', import.meta.url), 'utf8')
const { ast } = parse(source).descriptor.template
const card = ast.children[0].children.find((node) =>
  node.props?.some((prop) => prop.value?.content?.split(' ').includes('patrol-card'))
)
const render = compile(card.loc.source, { isCustomElement: () => true })

function textOf(node) {
  if (Array.isArray(node)) return node.map(textOf).join(' ')
  if (typeof node === 'string') return node
  if (node?.type === Comment) return ''
  return node?.children ? textOf(node.children) : ''
}

test('巡检卡片区分首次确认、恢复原批准和恢复原取消', () => {
  for (const [decision, message] of [
    [undefined, '计划等待人工确认，尚未写入数据库'],
    [true, '原决定为批准执行，恢复处理可能重新执行原计划，已提交的报告和预警会自动去重。'],
    [true, '原决定为批准执行，已执行 3 个动作，待同步运行状态'],
    [false, '原决定为取消动作，待同步运行状态']
  ]) {
    const recovery = decision !== undefined
    const patrol = {
      run_id: 1,
      reused: true,
      confirmation: { recovery_only: recovery, decided_approved: decision },
      action_message: message
    }
    const text = textOf(render({ patrol, openRun() {} }, []))
    assert.ok(text.includes(message), text)
    if (recovery) {
      assert.doesNotMatch(text, /尚未写入|待确认运行|处理确认/)
      assert.match(text, /恢复/)
    }
  }
})

test('复查失败时显示原计划和历史入口，不宣称没有待确认动作', () => {
  const patrol = {
    run_id: 8,
    confirmation: null,
    error: '暂时无法核实待确认状态，请稍后刷新运行历史',
    plan: { pending_actions: [{ title: '标记商品待复核', product_id: 1 }] }
  }
  const block = render({ patrol, openRun() {} }, [])
  const text = textOf(block)
  assert.ok(block.children.some((child) => child?.props?.title === patrol.error))
  assert.match(text, /标记商品待复核/)
  assert.match(text, /查看本次运行/)
  assert.doesNotMatch(text, /未产生需要确认|尚未写入|巡检完成/)
})

test('历史页显示恢复风险，只允许按原决定恢复', () => {
  const history = readFileSync(new URL('../src/views/History.vue', import.meta.url), 'utf8')
  const root = parse(history).descriptor.template.ast
  function findBlock(node) {
    if (node.props?.some((p) => p.exp?.content === 'detail.pending_confirmation')) return node
    return node.children?.map(findBlock).find(Boolean)
  }
  const renderBlock = compile(findBlock(root).loc.source, { isCustomElement: () => true })
  for (const approved of [true, false]) {
    const reason = approved ? '恢复处理可能重新执行原计划' : '恢复处理将按原决定取消'
    const task = { actions: [], reason, recovery_only: true, decided_approved: approved }
    const clicked = []
    const block = renderBlock(
      {
        detail: { pending_confirmation: task },
        confirming: false,
        handleConfirm: (value) => clicked.push(value)
      },
      []
    )
    const elements = []
    function collect(node) {
      if (Array.isArray(node)) return node.forEach(collect)
      if (!node || typeof node !== 'object') return
      elements.push(node)
      collect(node.children)
    }
    collect(block)
    assert.ok(elements.some((node) => node.props?.title === reason))
    const buttons = elements.filter((node) => node.type === 'el-button')
    assert.equal(buttons.length, 1)
    assert.match(textOf(buttons[0]), /恢复处理/)
    buttons[0].props.onClick()
    assert.deepEqual(clicked, [approved])
  }
})

test('首个错误事件可恢复已核实的确认卡片，已处理的卡片必须撤销', () => {
  const chat = readFileSync(new URL('../src/views/Chat.vue', import.meta.url), 'utf8')
  const script = parse(chat).descriptor.scriptSetup.content
  // 直接调用页面传给流式接口的错误回调，避免用另一份模拟逻辑替代它。
  const handler = script.slice(script.indexOf('onError:'), script.indexOf('onDone:'))
  const round = { plan: null, confirmation: null }
  const onError = new Function('round', 'return ({' + handler + '}).onError')(round)
  const plan = { pending_actions: [{ type: 'send_alert' }] }
  const confirmation = { thread_id: 'pending', actions: plan.pending_actions }
  onError('读取失败', { awaiting_confirmation: true, plan, confirmation, run_id: 7 })
  assert.equal(round.runId, 7)
  assert.deepEqual(round.plan, plan)
  assert.deepEqual(round.confirmation, confirmation)
  onError('网络中断', {})
  assert.deepEqual(round.confirmation, confirmation)
  onError('历史页已处理', { awaiting_confirmation: false, action_message: '已处理' })
  assert.equal(round.confirmation, null)
  assert.equal(round.actionMessage, '已处理')
})
