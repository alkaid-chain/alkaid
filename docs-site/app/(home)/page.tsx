import Link from 'next/link';

const paths = [
  { title: '买家：调用模型', desc: 'OpenAI 兼容接口，先托管、验完才结算。', href: '/docs/buyer', tag: '已上线' },
  { title: '矿工：领分片', desc: '闲置硬件领整数块，按真实订单赚钱。', href: '/docs/miner', tag: '已上线' },
  { title: '开发者：规范与验证', desc: '整数规范、哈希链、抽查审计、子网模板。', href: '/docs/developer', tag: '部分原型' },
  { title: '训练：LoRA SFT', desc: '整数 LoRA 训练租户，审计可重算。', href: '/docs/training/lora-sft', tag: '本地原型' },
];

export default function HomePage() {
  return (
    <main className="mx-auto flex w-full max-w-5xl flex-1 flex-col px-6 py-20">
      <p className="mb-4 text-sm font-medium tracking-[0.2em] text-fd-primary">ALKAID · 北斗第七星 · 破军</p>
      <h1 className="max-w-3xl text-4xl font-bold leading-tight tracking-tight md:text-6xl">
        数学自动拆分的
        <br />
        整数矩阵块超算网
      </h1>
      <p className="mt-6 max-w-2xl text-lg leading-relaxed text-fd-muted-foreground">
        模型和任务被拆成整数块，闲置硬件各领一块算；结果逐比特可审计，改 1 bit 必检出；买家先托管、验完才结算。零发行——矿工收入只来自真实订单。
      </p>
      <div className="mt-10 flex flex-wrap gap-3">
        <Link href="/docs" className="rounded-full bg-fd-primary px-6 py-3 font-medium text-fd-primary-foreground transition hover:opacity-90">读文档</Link>
        <Link href="/docs/quickstart" className="rounded-full border border-fd-border px-6 py-3 font-medium transition hover:bg-fd-accent">选你的路径</Link>
      </div>
      <div className="mt-16 grid gap-4 sm:grid-cols-2">
        {paths.map((p) => (
          <Link key={p.href} href={p.href} className="group rounded-2xl border border-fd-border bg-fd-card p-6 transition hover:border-fd-primary/60">
            <div className="flex items-center justify-between gap-3">
              <h2 className="font-semibold">{p.title}</h2>
              <span className="rounded-full border border-fd-border px-2.5 py-0.5 text-xs text-fd-muted-foreground">{p.tag}</span>
            </div>
            <p className="mt-2 text-sm leading-relaxed text-fd-muted-foreground">{p.desc}</p>
            <p className="mt-4 text-sm font-medium text-fd-primary">开始 <span aria-hidden>→</span></p>
          </Link>
        ))}
      </div>
      <p className="mt-14 border-t border-fd-border pt-6 text-sm text-fd-muted-foreground">
        状态标注以实测为准：已上线、本地原型、路线图分开写，未上线的不假装上线。
      </p>
    </main>
  );
}
