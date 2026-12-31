#![allow(non_snake_case)]
#![allow(non_upper_case_globals)]
#![allow(non_camel_case_types)]
#![allow(unused_assignments)]
#![allow(unreachable_patterns)]

pub const cap: i64 = 4611686018427387904i64;

pub const zero: i64 = 0i64;

#[derive(PartialEq, Clone, Copy)]
pub enum verdict
{
    Applied,
    Duplicate,
    Rejected
}

pub fn adjudicate_assign(same_owner: bool, model_match: bool, rep_permille: i64) -> verdict
{
    if same_owner
    { verdict::Rejected }
    else if ! model_match
    { verdict::Rejected }
    else if rep_permille < 300i64 { verdict::Rejected } else { verdict::Applied }
}

#[derive(PartialEq, Clone, Copy)]
pub struct __InferenceCore_verdict_int64_t
{ pub fst: verdict, pub snd: i64 }

pub fn adjudicate_reward(
    already_paid: bool,
    real_demand: bool,
    balance: i64,
    out_tokens: i64,
    quality_permille: i64,
    rate: i64
) ->
    __InferenceCore_verdict_int64_t
{
    if already_paid
    { __InferenceCore_verdict_int64_t { fst: verdict::Duplicate, snd: balance } }
    else if ! real_demand
    { __InferenceCore_verdict_int64_t { fst: verdict::Rejected, snd: balance } }
    else if out_tokens <= 0i64
    { __InferenceCore_verdict_int64_t { fst: verdict::Rejected, snd: balance } }
    else if out_tokens > 10000000i64
    { __InferenceCore_verdict_int64_t { fst: verdict::Rejected, snd: balance } }
    else if quality_permille <= 0i64
    { __InferenceCore_verdict_int64_t { fst: verdict::Rejected, snd: balance } }
    else if quality_permille > 10000i64
    { __InferenceCore_verdict_int64_t { fst: verdict::Rejected, snd: balance } }
    else if rate <= 0i64
    { __InferenceCore_verdict_int64_t { fst: verdict::Rejected, snd: balance } }
    else if rate > 1000000i64
    { __InferenceCore_verdict_int64_t { fst: verdict::Rejected, snd: balance } }
    else if balance < 0i64
    { __InferenceCore_verdict_int64_t { fst: verdict::Rejected, snd: balance } }
    else if balance > cap
    { __InferenceCore_verdict_int64_t { fst: verdict::Rejected, snd: balance } }
    else
    {
        let credits: i64 =
            out_tokens.wrapping_mul(quality_permille).wrapping_mul(rate).wrapping_div(1000000i64);
        if credits > cap.wrapping_sub(balance)
        { __InferenceCore_verdict_int64_t { fst: verdict::Rejected, snd: balance } }
        else
        {
            __InferenceCore_verdict_int64_t
            { fst: verdict::Applied, snd: balance.wrapping_add(credits) }
        }
    }
}

#[derive(PartialEq, Clone, Copy)]
pub struct __InferenceCore_verdict_int64_t_int64_t
{ pub fst: verdict, pub snd: i64, pub thd: i64 }

pub fn adjudicate_canary(passed: bool, rep_permille: i64, balance: i64, slash_amt: i64) ->
    __InferenceCore_verdict_int64_t_int64_t
{
    if balance < 0i64
    {
        __InferenceCore_verdict_int64_t_int64_t
        { fst: verdict::Rejected, snd: rep_permille, thd: balance }
    }
    else if passed
    {
        let rep·: i64 =
            if rep_permille > 990i64 { 1000i64 } else { rep_permille.wrapping_add(10i64) };
        __InferenceCore_verdict_int64_t_int64_t { fst: verdict::Applied, snd: rep·, thd: balance }
    }
    else
    {
        let take: i64 =
            if slash_amt > balance { balance } else if slash_amt < 0i64 { zero } else { slash_amt };
        __InferenceCore_verdict_int64_t_int64_t
        {
            fst: verdict::Applied,
            snd: rep_permille.wrapping_div(2i64),
            thd: balance.wrapping_sub(take)
        }
    }
}

// ---- C ABI shim for the Python gateway (ctypes). Added by hand to the
// extraction product; the proved functions above are untouched.
// verdict codes: 0=Applied, 1=Duplicate, 2=Rejected.
fn verdict_code(v: verdict) -> i32 {
    match v { verdict::Applied => 0, verdict::Duplicate => 1, verdict::Rejected => 2 }
}

#[no_mangle]
pub extern "C" fn cin_adjudicate_assign(same_owner: bool, model_match: bool, rep_permille: i64) -> i32 {
    verdict_code(adjudicate_assign(same_owner, model_match, rep_permille))
}

#[no_mangle]
pub extern "C" fn cin_adjudicate_reward(
    already_paid: bool, real_demand: bool, balance: i64,
    out_tokens: i64, quality_permille: i64, rate: i64,
    out_balance: *mut i64,
) -> i32 {
    let r = adjudicate_reward(already_paid, real_demand, balance, out_tokens, quality_permille, rate);
    if !out_balance.is_null() { unsafe { *out_balance = r.snd; } }
    verdict_code(r.fst)
}

#[no_mangle]
pub extern "C" fn cin_adjudicate_canary(
    passed: bool, rep_permille: i64, balance: i64, slash_amt: i64,
    out_rep: *mut i64, out_balance: *mut i64,
) -> i32 {
    let r = adjudicate_canary(passed, rep_permille, balance, slash_amt);
    if !out_rep.is_null() { unsafe { *out_rep = r.snd; } }
    if !out_balance.is_null() { unsafe { *out_balance = r.thd; } }
    verdict_code(r.fst)
}
