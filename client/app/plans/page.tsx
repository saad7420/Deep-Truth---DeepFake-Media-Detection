"use client";

/* ============================================================================
   DEEP TRUTH — PLANS
   ----------------------------------------------------------------------------
   Plans, prices and limits come from GET /api/plans (server/app/plans.py),
   the same table the server enforces on every upload. Changing plan calls
   POST /api/billing/plan, which is DEMO billing: the plan switches straight
   away and nothing is charged. Swap in a payment provider before going live.
   ========================================================================= */

import { useState } from "react";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { ArrowRight, Check, Info, Loader2, X } from "lucide-react";

import AppShell from "@/app/components/AppShell";
import { resetDate } from "@/app/components/PlanWidgets";
import { ME_KEY, useAuth } from "@/app/hooks/use-auth";
import { useToast } from "@/app/hooks/use-toast";
import { plansApi, type Billing, type Plan } from "@/app/lib/api-client";
import { cn } from "@/app/lib/utils";

const ORDER = ["free", "starter", "business", "enterprise"];
const money = (n: number) => `$${n.toLocaleString()}`;

export default function PlansPage() {
  const { account } = useAuth();
  const { toast } = useToast();
  const qc = useQueryClient();
  const [billing, setBilling] = useState<Billing>(account?.plan !== "free" ? (account?.billing ?? "monthly") : "monthly");
  const [pending, setPending] = useState<Plan | null>(null);

  const { data, isLoading, isError, error } = useQuery({ queryKey: ["plans"], queryFn: () => plansApi.list(), staleTime: 300_000 });
  const plans = data?.plans ?? [];

  const change = useMutation({
    mutationFn: ({ plan, billing }: { plan: Plan; billing: Billing }) => plansApi.change(plan.id, billing),
    onSuccess: (user) => {
      qc.setQueryData(ME_KEY, user);
      setPending(null);
      toast({ title: `You're on ${user.planName}`, description: `${user.usage.limit.toLocaleString()} detections a month are now available.` });
    },
    onError: (e: Error) => toast({ title: "Couldn't change plan", description: e.message, variant: "destructive" }),
  });

  const savings = plans.filter((p) => p.annualSavings > 0);

  return (
    <AppShell width="wide">
      <header className="mx-auto max-w-2xl text-center">
        <p className="eyebrow mb-4">Plans</p>
        <h1 className="text-4xl font-semibold tracking-[-0.035em] text-white sm:text-5xl">Choose your plan</h1>
        <p className="mt-4 text-[17px] text-slate-400">Upgrade or downgrade anytime. No hidden fees.</p>
        {account && (
          <p className="mt-5 text-sm text-slate-500">
            You&apos;re on <span className="font-semibold text-white">{account.planName}</span> ·{" "}
            <span className="tabular">{account.usage.used.toLocaleString()} / {account.usage.limit.toLocaleString()}</span> detections used
            this month · resets {resetDate(account.usage.periodEnd)}
          </p>
        )}
      </header>

      {/* Billing toggle */}
      <div className="panel mx-auto flex w-full max-w-md items-center justify-center gap-1 rounded-full p-1.5">
        {(["monthly", "annual"] as const).map((b) => (
          <button
            key={b}
            onClick={() => setBilling(b)}
            aria-pressed={billing === b}
            className={cn(
              "flex flex-1 items-center justify-center gap-2 rounded-full px-5 py-2.5 text-[15px] font-semibold capitalize transition-colors",
              billing === b ? "bg-slate-800 text-white shadow" : "text-slate-400 hover:text-white",
            )}
          >
            {b}
            {b === "annual" && (
              <span className="rounded-full bg-emerald-500/15 px-2 py-0.5 text-xs font-bold text-emerald-400">Save 20%</span>
            )}
          </button>
        ))}
      </div>

      {billing === "monthly" && savings.length > 0 && (
        <div className="flex items-start gap-3 rounded-2xl border border-indigo-500/30 bg-indigo-500/10 px-5 py-4 text-[15px] text-indigo-300">
          <ArrowRight className="mt-0.5 h-5 w-5 shrink-0" />
          <p>
            Switch to annual and save{" "}
            {savings.map((p, i) => (
              <span key={p.id}>
                <strong className="font-bold">
                  {money(p.annualSavings)}/year on {p.name}
                </strong>
                {i < savings.length - 2 ? ", " : i === savings.length - 2 ? ", or " : ". "}
              </span>
            ))}
            <button onClick={() => setBilling("annual")} className="font-bold underline underline-offset-4 hover:text-indigo-200">
              Switch to annual
            </button>
          </p>
        </div>
      )}

      {isLoading && (
        <div className="grid place-items-center py-24">
          <Loader2 className="h-6 w-6 animate-spin text-slate-500" />
        </div>
      )}
      {isError && <p className="py-16 text-center text-slate-400">{error.message}</p>}

      <div className="grid grid-cols-1 gap-5 pt-4 md:grid-cols-2 xl:grid-cols-4">
        {plans.map((p) => {
          const price = billing === "annual" ? p.annualPrice : p.monthlyPrice;
          const current = account?.plan === p.id && (p.id === "free" || account.billing === billing);
          const samePlanOtherBilling = account?.plan === p.id && !current;
          const rank = ORDER.indexOf(p.id) - ORDER.indexOf(account?.plan ?? "free");
          const label = samePlanOtherBilling ? `Switch to ${billing}` : rank > 0 ? "Upgrade" : "Downgrade";
          return (
            <div
              key={p.id}
              className={cn("panel relative flex flex-col p-7", p.popular && "border-indigo-500/60 ring-1 ring-indigo-500/40")}
            >
              {p.popular && (
                <span className="absolute -top-3.5 left-1/2 -translate-x-1/2 rounded-full bg-indigo-600 px-4 py-1 text-sm font-bold text-snow">
                  Most popular
                </span>
              )}
              <h2 className="text-2xl font-semibold tracking-tight text-white">{p.name}</h2>
              <p className="mt-1.5 text-[15px] text-slate-400">{p.tagline}</p>

              <p className="mt-7 flex items-baseline gap-1">
                <span className="tabular text-5xl font-bold tracking-[-0.04em] text-white">{money(price)}</span>
                {price > 0 && <span className="text-lg text-slate-500">/mo</span>}
              </p>
              <p className="mt-2 h-5 text-sm text-slate-500">
                {price === 0 ? "Free forever" : billing === "annual" ? `Billed ${money(price * 12)} yearly` : "Billed monthly"}
              </p>

              <div className="mt-6 space-y-1 text-[15px] text-slate-300">
                <p>
                  <strong className="text-white">{p.detectionsPerMonth.toLocaleString()}</strong> detections/mo
                </p>
                <p>
                  Voice <strong className="text-white">{p.maxMediaSeconds / 60} min</strong> · Video{" "}
                  <strong className="text-white">{p.maxMediaSeconds / 60} min</strong>
                </p>
              </div>

              <div className="my-6 h-px bg-slate-800" />

              {current ? (
                <p className="flex h-12 items-center justify-center rounded-xl text-[15px] font-semibold text-slate-500">Current plan</p>
              ) : (
                <button
                  onClick={() => setPending(p)}
                  className={cn(
                    "flex h-12 items-center justify-center gap-2 rounded-xl text-[15px] font-semibold transition-colors",
                    rank > 0 || samePlanOtherBilling
                      ? "bg-indigo-600 text-snow hover:bg-indigo-500"
                      : "border border-slate-700 text-slate-300 hover:border-slate-500 hover:text-white",
                  )}
                >
                  {label}
                  {(rank > 0 || samePlanOtherBilling) && <ArrowRight className="h-4 w-4" />}
                </button>
              )}

              <ul className="mt-7 space-y-3">
                {p.features.map((f) => (
                  <li key={f} className="flex gap-3 text-[15px] leading-snug text-slate-300">
                    <Check className="mt-0.5 h-4 w-4 shrink-0 text-emerald-400" strokeWidth={2.5} />
                    {f}
                  </li>
                ))}
              </ul>
            </div>
          );
        })}
      </div>

      {data?.demoBilling && (
        <p className="flex items-center justify-center gap-2 text-center text-sm text-slate-500">
          <Info className="h-4 w-4" /> Demo billing: plan changes apply immediately and no payment is taken.
        </p>
      )}

      {pending && (
        <ConfirmChange
          plan={pending}
          billing={pending.id === "free" ? "monthly" : billing}
          busy={change.isPending}
          onCancel={() => setPending(null)}
          onConfirm={() => change.mutate({ plan: pending, billing: pending.id === "free" ? "monthly" : billing })}
          usedThisMonth={account?.usage.used ?? 0}
        />
      )}
    </AppShell>
  );
}

function ConfirmChange({
  plan,
  billing,
  busy,
  onCancel,
  onConfirm,
  usedThisMonth,
}: {
  plan: Plan;
  billing: Billing;
  busy: boolean;
  onCancel: () => void;
  onConfirm: () => void;
  usedThisMonth: number;
}) {
  const price = billing === "annual" ? plan.annualPrice : plan.monthlyPrice;
  const overLimit = usedThisMonth >= plan.detectionsPerMonth;
  return (
    <div className="fixed inset-0 z-[100] grid place-items-center bg-[#011325]/60 p-4 backdrop-blur-sm" onClick={onCancel}>
      <div role="dialog" aria-modal="true" onClick={(e) => e.stopPropagation()} className="panel animate-fade-up relative w-full max-w-md p-8 shadow-2xl">
        <button onClick={onCancel} aria-label="Close" className="absolute right-4 top-4 rounded-full p-2 text-slate-500 hover:bg-slate-800 hover:text-white">
          <X className="h-4 w-4" />
        </button>
        <p className="eyebrow mb-3">Confirm plan change</p>
        <h2 className="text-2xl font-semibold tracking-tight text-white">Switch to {plan.name}</h2>
        <div className="mt-5 space-y-2 rounded-xl bg-slate-800/40 p-4 text-[15px] text-slate-300">
          <p className="flex justify-between">
            <span>Price</span>
            <span className="font-semibold text-white">
              {price === 0 ? "Free" : `${money(price)}/mo${billing === "annual" ? ` · ${money(price * 12)}/yr` : ""}`}
            </span>
          </p>
          <p className="flex justify-between">
            <span>Detections</span>
            <span className="font-semibold text-white">{plan.detectionsPerMonth.toLocaleString()} / month</span>
          </p>
          <p className="flex justify-between">
            <span>Voice & video length</span>
            <span className="font-semibold text-white">up to {plan.maxMediaSeconds / 60} min</span>
          </p>
        </div>
        {overLimit && (
          <p className="mt-4 text-sm text-amber-400">
            You&apos;ve already used {usedThisMonth.toLocaleString()} detections this month, so new uploads will be blocked on this plan
            until it resets.
          </p>
        )}
        <p className="mt-4 text-sm text-slate-500">Demo billing — no payment is taken. The change applies immediately.</p>
        <div className="mt-7 flex gap-3">
          <button
            onClick={onConfirm}
            disabled={busy}
            className="flex h-12 flex-1 items-center justify-center gap-2 rounded-full bg-indigo-600 font-semibold text-snow hover:bg-indigo-500 disabled:opacity-60"
          >
            {busy && <Loader2 className="h-4 w-4 animate-spin" />}
            Confirm
          </button>
          <button onClick={onCancel} className="pill-btn pill-outline h-12 justify-center px-6">
            Cancel
          </button>
        </div>
      </div>
    </div>
  );
}
