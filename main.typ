#import "@preview/ilm:1.4.2": *

#set text(lang: "en")

#show: ilm.with(
  title: [ECE 49600 Final Research Report],
  author: "Mridulla Ganesh",
  date: datetime(year: 2025, month: 12, day: 23),
  // abstract: [
  //   'Ilm (Urdu: #text(lang: "ur", font: ("Noto Nastaliq Urdu", "Noto Naskh Arabic"), size: 0.8em)[عِلْم]) is the Urdu term for knowledge. In its general usage, 'ilm may refer to knowledge of any specific thing or any form of "learning". Subsequently, the term came to be used to refer to various categories of "sciences", especially when used in its plural form ('ulum).
  // ],
  // preface: [
  //   #align(center + horizon)[
  //     Thank you for using this template #emoji.heart,\ I hope you like it #emoji.face.smile
  //   ]
  // ],
  bibliography: bibliography("refs.bib"),
  figure-index: (enabled: false),
  table-index: (enabled: false),
  listing-index: (enabled: false),
)

= Introduction
In recent years, Artificial Intelligence models have been growing rapidly in
size and ability. In order to support this growth, there needs to be growth in
computing infrastructure as well. Improving the hardware, networks, and
communication protocols that allow for these models to operate is just as
important as the algorithms themselves.

Our main focus is on the communication protocols during AI training. Frequently,
the limiting factor for training speed are communication bottlenecks. Our goal
is to help reduce these bottlenecks during training to improve the efficiency of
training.

The rapid growth of large scale machine learning models has led to an increasing
reliance on distributed training across clusters of interconnected compute
nodes. In these systems, training is parallelized across multiple devices.

// = Research Content and Objectives (2 pages)
// During the course of the semester, there was a great emphasis placed on learning all the required background concepts to be an informed researcher in the field. As an undergraduate student, I had never worked with many of these advanced topics in machine learning and computer networks.

= Background
A large portion of what I worked on this semester was getting up to speed with
all the background conceepts required to be an informed researcher in the field.
In this section, I have detailed a large portion of the things that I learned
during the course of this semester.

== Machine Learning Models and Training Workloads
// Things I need to define here:
// + What is ML
// + How are models trained
// + Gradient Descent etc
// + Layers
// + Deep learning vs x vs y vs z
// + Sparse Models - mixture of experts
// + How are training workloads set up

Machine learning is a subfield of artificial intelligence in which computer
algorithms learn patterns from training data to make predictions or decisions on
previously unseen inputs. These models are mathematical structures that
generalize traditional regression techniques by automatically adjusting their
parameters during training to capture complex relationships in the data.

In order for the model to 'find' the appropriate parameters to produce the
expected output, it must go through a training process. The model is presented
with a large dataset, and basd on the input, makes a prediction. The
prediction's error is quantified by a loss function, and the model's internal
parameters are adjusted to minimize this loss.

The parameters are adjusted through a process known as gradient descent. This is
an optimization algorithm that moves the model's parameters in the direction of
the steepest descent of the loss functoin. The direction is determined by the
gradient, which represented the partial derivatives of hte loss function with
respect to each parameter.

Since computing the true gradient over the entire dataset would be too
computationally intensive, a technqiue called stochastic gradient descent is
used. This technique estimates the overall gradient using only a small selection
of the data.

== Distributed Training for Large Scale AI
Due to the massize size and complexity of modern large-scale machine learning
models, it can be very difficult to perform all the necessary training
operations on a single device. This technique allows us to overcome the limits
of single device memory and compute by splitting up the training workload and
sharing it amongst multiple processors, called worker nodes. The worker nodes
allow us to exploit parallelism to reduce the training time.

There are two main types of distributed training: Data Parallelism, Model
Parallelism.

=== Data Parallelism
In data parallelism, the training dataset is split amongst the different worker
nodes. Each worker node holds a copy of the machine learning model and is given
a subset of the training data. It is important to to ensure that each node has
the capacity to support the model that is beiing traied. Each node then
independently performs gradient descent and updates their corresponding models.
The changes then need to be synchronized amongst all nodes to ensure a
consistent model.

=== Model Parallelism
In model parallelism, the model itself is split into different parts and
distributed amongnst the worker nodes. Each portion of the model is then trained
using the same data. This is useful when the machine learning model is too large
for a single node to handle. The compute and memory requirements are usually
lower than if a single node had to run the whole model. Model parallelism can
also be combined with data parallelism, so that each segment of the model
processes a different portion of the input data.

There are three main types of model parallelism, each defined by the way the
model is partitioned.

==== Pipeline Parallelism
Pipeline parallelism is when the model is partioned sequentially, with each
stage of the model hosted on a separate worker node. The training data is
processed in order through each of the stages. This pipelined structure can
improve the data throughput. However, this structure can also increase latency
as the later stages must remain idle until the previous stages have finished
processing the first batches of training data.

==== Tensor Parallelism
Tensor parallelism is used when even a single layer of the machine learning
model requires too much computational power or storage to fit onto a single
device. The parameters of a single layer are split amongst multiple worker
nodes. Each device computes parts of a single layer's operations, and the
results are aggregated to produce the output.

==== Expert Parallelism
Expert parallelism is used for models with the mixture-of-experts architecture.
Each of the experts are distributed across multiple worker nodes. During
training, experts are selected based on the input type, which is then processed
in parallel. The results are then aggregated to produce the output.

== Communication Patterns in Distributed AI Training
All the parallelism strategies described above allow training to take place on
multiple different devices, allowing for more efficent use of computational
resources. But, splitting the model adds extra steps in the form of parameter
synchronization stages. Studying this part of the training process is crucial,
as a lot of latency can be added to the system due to communication bottlenecks.

The synchronization stages require frequent exchange of gradient and parameter
data across the network. To minimize the latency impact of these transfers,
specialized and optimized software is needed to manage the low level data
movement and collective operations. Communication in modern datacenters is often
handled through the NVIDIA Collective Communications Library (NCCL). This
library supports a number of important communication primitives that are crucial
for training distributed machine learning systems. It is important to understand
the patterns of each of these communication operations, and to know when to use
each.

=== All-Reduce
The all-reduce operation is used for performing reductions on data across
devices, and writing the result into each device. This operation is most
frequently used to aggregate and average the local gradients after the backward
pass across all GPUs, and ensures that all copies of the model update
identically.

#figure(image("allreduce.png", width: 80%), caption: [
  All-Reduce Operation
])

=== Broadcast
The broadcast operation copies one piece of data from one device into the memory
of all devices. This operation is used in the parameter server architecture to
send the updated parameters from a central server back to all worker nodes. It
is can also be used at the start of training to ensure that all the workers
start with the same initial model weights.

#figure(image("broadcast.png", width: 80%), caption: [
  Broadcast Operation
])

=== Reduce
The reduce operation perfroms the same oepration as all-reduce, but only writes
the result into one device. A reduce operation followed by a broadcast is
equivalent to the all-reduce operation. This is used in the parameter server
architecture where each worker sends its local gradient to a central server for
aggregation.

#figure(image("reduce.png", width: 80%), caption: [
  Reduce Operation
])

=== All-Gather
The all-gather operation aggregates the data across devices, andw rites the
result into each device. It is often used in model parallelism setups to collect
the partial outputs from multiple devices so that the next layer can recieve the
full tensor.

#figure(image("allgather.png", width: 80%), caption: [
  All-Gather Operation
])

=== Reduce-Scatter
The reduce-scatter operation performs the same operation as the reduce
operation, except the result is scattered in equal blocks amongst devices. This
is often used as an optimized step within more complex algorithms like Ring
All-Reduce to break down the communication of large tensors. It is also used in
some data parallelism setups to reduce the communication of large gradients by
combining the reduce and scatter steps.

#figure(image("reducescatter.png", width: 80%), caption: [
  Reduce-Scatter Operation
])

=== Recursive Doubling

== Datacenter Network Architectures
The massive communication demands of collective operations require a network
design optimized for high bandwidth and low latency. Meeting these requirements
depends on the network topology, which dictates the path and hop count for data,
and the physical interconnect technologies, which define the speed and
efficiency of data movement over the wire.

=== Topology
Datacenter networks consist of a series of interconnected nodes. The network
topology describes how the nodes are arranged in relation to one another. This
in turn dictates how data moves through the network. Choosing an efficent
topolgy is very important for training machine learning models, as network
congestion can severly affect training performance.

==== Leaf-Spine Topology
The leaf spine topology is a two layer network topology composed of 'leaf' and 'spine'
switches. Leaf switches are connected directly to the compute elements in the
node. These switches are then connected to the spine swtiches.

#figure(image("leaf-spine-architecture.svg", width: 80%), caption: [
  Leaf-Spine Topology
])

==== Torus Topology
The torus topology connects every device with the one beside it, and connects
the first and last devices to each other. The devices can be connected in the
form of a one, two or three-dimensional torus.

#figure(image("torus.png", width: 50%), caption: [
  Torus Topology
])

// ==== Dragonfly Topology

=== Physical Interconnect Technologies

==== RDMA

==== RoCE

==== EQDS

== Datacenter Network Stack and Protocols

== Network Performance Bottlenecks in AI Training

== Existing Approaches to Network Optimization for AI Training

= Research Overview
Modern large-scale AI training systems have computation communication and
network infrastructure. As model sizes and training worklods continue to grow,
understanding the behavior of training workloads at massive scale requires
simulation based approaches that can capture complex system interactions iwhtout
requiring access to large physical clusters. My main role during this semester
was to improve my understanding of these network simulation tools, and
understand how to exploit their features to extract the information we
need.Gaining this understanding was a necessary prerequisite for contributing to
long-term research efforts.

The research involved working with large simulattor frameworks designed to model
AI training workloads and their integration with datacenter networks. The
frameworks operate across multiple layers of abstracton, ranging from high level
represeentatitons of network training algorithms, to low level models of network
communication and packet traversal. Effective use of these tools requires
familiarity with machine learning concepts, system architecture and networking.

Simulation plays an important role in studying network performance as it allows
for experimentation across a range of configurations and scales. The simulation
can be used to model the communication patterns generated by distributed
training algorithms adn the behavior of the underlying datacenter network. This
approach allows us to explore the impact of architectural and algorithmic
choices wihtout the cost and logistical constraints of deploying a hardware
system. However, simulation based studies introduce their own challenges.
Accurately interpreting simulation results requires underestanding the
assumptions and abstractions used at each layer of the simulator.

The simulation toolchain I focused on is called `SimAI`, which is a colletction
of multiple components responsiible for modeling different aspects of
distributed AI training. It includes mechanisms for generating training
workloads, translatitng the workloads into communication operations, and
simulating their execution over a modeled datacenter network.

`SimAI` uses a simplified version of `AstraSim`, which is used to represent the
behavior of distributed training systems. `AICB` provides the functionality to
generate workloads in thef orm of collective communication operations
corresponding to sepcific model configurations. Network level behavior is
modeled using simulation backends derived from `ns-3`, which allows for packet
level analysis of communication performance. Together, these components form a
layered simulation pipeline that maps high level training algorithms to low
level network activity.

Understanding the reseponsibilities and limitations of each component was a
central focus during this semester. Establishing this understanding allowed for
further exploration of system behavior, debugging execution issues, and analysis
of communication, which are described in later sections.

= Methodology and Workflow
This semester, I followed a more exploratory ressearch methodology. Rather than
starting with a fixed hypothesis or optimization target, I spent time exploring
the tools and refining my understanding.

Gven the complexity of the simulation stack, the first step was to identify the
relevant and important system components and execution paths.

= Toolchain and System Exploration

= Debugging, Analysis and Iteration

= Communcation Analysis

= Observations and Research Insights

= Future Directions

= Conclusion

// = Layout
// The template uses `A4` as its page size, you can specify a different #link("https://typst.app/docs/reference/layout/page#parameters-paper")[paper size string] using:
//
// ```typst
// #show: ilm.with(
//   paper-size: "us-letter",
// )
// ```
//
// 'Ilm display's its content in the following order:
// + Cover page
// + Preface page (if defined)
// + Table of contents (unless disabled)
// + Body (your main content)
// + Appendix (if defined)
// + Bibliography (if defined)
// + Indices (if enabled) --- index of figures (images), tables, or listings (code blocks)
//
// == Cover
// The cover/title page has a title, author, date, and abstract which is a short description shown under the author name:
//
// ```typst
// #show: ilm.with(
//   title: [Your Title],
//   author: "Author Name",
//   date: datetime(year: 2024, month: 03, day: 19),
//   abstract: [Your content goes here],
// )
// ```
//
// Only the `title` and `author` fields are necessary; `date` and `abstract` are optional.
//
// By default, the date is shown in the format: `MMMM DD, YYYY`. You can change the date format by specifying a different format string:
//
// ```typst
// #show: ilm.with(
//   date-format: "[month repr:long] [day padding:zero], [year repr:full]",
// )
// ```
//
// See Typst's #link("https://typst.app/docs/reference/foundations/datetime/#format")[official documentation] for more info on how date format strings are defined.
//
// == Preface
// The preface content is shown on its own separate page after the cover page.
//
// You can define it using:
//
// ```typst
// #show: ilm.with(
//   preface: [
//     = Preface Heading
//     Your content goes here.
//   ],
// )
// ```
//
// #emoji.fire Tip: if your preface is quite long then you can define it in a separate file and import it in the template definition like so:
//
// ```typst
// #show: ilm.with(
//   // Assuming your file is called `preface.typ` and is
//   // located in the same directory as your main Typst file.
//   preface: [#include "preface.typ"],
// )
// ```
//
// == Table of Contents
// By default, 'Ilm display a table of contents before the body (your main content). You can disable this behavior using:
//
// ```typst
// #show: ilm.with(
//   table-of-contents: none,
// )
// ```
//
// The `table-of-contents` option accepts the result of a call to the `outline()` function, so if you want to customize the behavior of table of contents then you can specify a custom `outline()` function:
//
// ```typst
// #show: ilm.with(
//   table-of-contents: outline(title: "custom title"),
// )
// ```
//
// See Typst's #link("https://typst.app/docs/reference/model/outline/")[official documentation] for more information.
//
// == Body
// By default, the template will insert a #link("https://typst.app/docs/reference/layout/pagebreak/")[pagebreak] before each chapter, i.e. first-level heading. You can disable this behavior using:
//
// ```typst
// #show: ilm.with(
//   chapter-pagebreak: false,
// )
// ```
//
// == Appendices
// The template can display different appendix, if you enable and define it:
//
// ```typst
// #show: ilm.with(
//   appendix: (
//     enabled: true,
//     title: "Appendix", // optional
//     heading-numbering-format: "A.1.1.", // optional
//     body: [
//       = First Appendix
//       = Second Appendix
//     ],
//   ),
// )
// ```
//
// The `title` and `heading-numbering-format` options can be omitted as they are optional and will default to predefined values.
//
// #emoji.fire Tip: if your appendix is quite long then you can define it in a separate file and import it in the template definition like so:
//
// ```typst
// #show: ilm.with(
//   appendix: (
//     enabled: true,
//     // Assuming your file is called `appendix.typ` and is
//     // located in the same directory as your main Typst file.
//     body: [#include "appendix.typ"],
//   ),
// )
// ```
//
// == Bibliography
// If your document contains references and you want to display a bibliography/reference listing at the end of the document but before the indices then you can do so by defining `bibliography` option:
//
// ```typst
// #show: ilm.with(
//   // Assuming your file is called `refs.bib` and is
//   // located in the same directory as your main Typst file.
//   bibliography: bibliography("refs.bib"),
// )
// ```
//
// The `bibliography` option accepts the result of a call to the `bibliography()` function, so if you want to customize the behavior of table of contents then you can do so by customizing the `bibliography()` function that you specify here. See Typst's #link("https://typst.app/docs/reference/model/bibliography/")[official documentation] for more information.
//
// == Indices
// The template also displays an index of figures (images), tables, and listings (code blocks) at the end of the document, if you enable them:
//
// ```typst
// #show: ilm.with(
//   figure-index: (
//     enabled: true,
//     title: "Index of Figures" // optional
//   ),
//   table-index: (
//     enabled: true,
//     title: "Index of Tables" // optional
//   ),
//   listing-index: (
//     enabled: true,
//     title: "Index of Listings" // optional
//   ),
// )
// ```
//
// The `title` option can be omitted as it is optional and will default to predefined values.
//
// == Footer
// If a page does not begin with a chapter then the chapter's name, to which the current section belongs to, is shown in the footer.
//
// Look at the page numbering for the current page down below. It will show "#upper[Layout]" next to the page number because the current subheading _Footer_ is part of the _Layout_ chapter.
//
// When we say chapter, we mean the the first-level or top-level heading which is defined using a single equals sign (`=`).
//
// = Text
// Typst defaults to English for the language of the text. If you are writing in a different language then you need to define you language before the 'Ilm template is loaded, i.e. before the `#show: ilm.with()` like so:
//
// ```typst
// #set text(lang: "de")
// #show: ilm.with(
//   // 'Ilm's options defined here.
// )
// ```
//
// By defining the language before the template is loaded, 'Ilm will set title for bibliography and table of contents as per your language settings as long as you haven't customized it already.
//
// == External links
// 'Ilm adds a small maroon circle to external (outgoing) links #link("https://github.com/talal/ilm")[like so].
//
// This acts as a hint for the reader so that they know that a specific text is a hyperlink. This is far better than #underline[underlining a hyperlink] or making it a #text(fill: blue)[different color]. Don't you agree?
//
// If you want to disable this behavior then you can do so by setting the concerning option to `false`:
//
// ```typst
// #show: ilm.with(
//   external-link-circle: false,
// )
// ```
//
// == Blockquotes
// 'Ilm also exports a `blockquote` function which can be used to create blockquotes. The function has one argument: `body` of the type content and can be used like so:
//
// ```typst
// #blockquote[
//   A wizard is never late, Frodo Baggins. Nor is he early. He arrives precisely when he means to.
//   --- Gandalf
// ]
// ```
//
// The above code will render the following:
//
// #blockquote[
//   A wizard is never late, Frodo Baggins. Nor is he early. He arrives precisely when he means to.
//   --- Gandalf
// ]
//
// == Small- and all caps
// 'Ilm also exports functions for styling text in small caps and uppercase, namely: `smallcaps` and `upper` respectively.
//
// These functions will overwrite the standard #link("https://typst.app/docs/reference/text/smallcaps/")[`smallcaps`] and #link("https://typst.app/docs/reference/text/upper/")[`upper`] functions that Typst itself provides. This behavior is intentional as the functions that 'Ilm exports fit in better with the rest of the template's styling.
//
// Here is how Typst's own #std-smallcaps[smallcaps] and #std-upper[upper] look compared to the 'Ilm ones:\
// #hide[Here is how Typst's own ] #smallcaps[smallcaps] and #upper[upper]
//
// They both look similar, the only difference being that 'Ilm uses more spacing between individual characters.
//
// If you prefer Typst's default spacing then you can still use it by prefixing `std-` to the functions:
//
// ```typst
// #std-smallcaps[your content here]
// #std-upper[your content here]
// ```
//
// == Tables
// In order to increase the focus on table content, we minimize the table's borders by using thin gray lines instead of thick black ones. Additionally, we use small caps for the header row. Take a look at the table below:
//
// #let unit(u) = math.display(math.upright(u))
// #let si-table = table(
//   columns: 3,
//   table.header[Quantity][Symbol][Unit],
//   [length], [$l$], [#unit("m")],
//   [mass], [$m$], [#unit("kg")],
//   [time], [$t$], [#unit("s")],
//   [electric current], [$I$], [#unit("A")],
//   [temperature], [$T$], [#unit("K")],
//   [amount of substance], [$n$], [#unit("mol")],
//   [luminous intensity], [$I_v$], [#unit("cd")],
// )
//
// #figure(caption: ['Ilm's styling], si-table)
//
// For comparison, this is how the same table would look with Typst's default styling:
//
// #[
//   #set table(inset: 5pt, stroke: 1pt + black)
//   #show table.cell.where(y: 0): it => {
//     v(0.5em)
//     h(0.5em) + it.body.text + h(0.5em)
//     v(0.5em)
//   }
//   #figure(caption: [Typst's default styling], si-table)
// ]
//
// = Code
// == Custom formatting
// 'Ilm uses the _Iosevka_@wikipedia_iosevka font for raw text instead of the default _Fira Mono_. If Iosevka is not installed then the template will fall back to Fira Mono.
//
// #let snip(cap) = figure(caption: cap)[
//   ```rust
//   fn main() {
//       let user = ("Adrian", 38);
//       println!("User {} is {} years old", user.0, user.1);
//
//       // tuples within tuples
//       let employee = (("Adrian", 38), "die Mobiliar");
//       println!("User {} is {} years old and works for {}", employee.0.1, employee.0.1, employee.1);
//   }
//   ```
// ]
//
// #[
//   #show raw: set text(font: "Fira Mono")
//   For comparison, here is what `code` in Fira Mono looks like:
//   #snip("Code snippet typeset in Fira Mono font")
// ]
//
// #[
//   #show raw: set text(font: ("Iosevka", "Fira Mono"))
//   and here is how the same `code` looks in Iosevka:
//   #snip("Code snippet typeset in Iosevka font")
// ]
//
// In the case that both code snippets look identical then it means that Iosevka is not installed on your computer.
//
// You can disable 'Ilm's custom raw text formatting using the `raw-text` option:
//
// ```typst
// #show: ilm.with(
//   raw-text: (
//     use-typst-defaults: true,
//   ),
// )
// ```
//
// Additionally, you can specify your own custom font and size using:
//
// ```typst
// #show: ilm.with(
//   raw-text: (
//     // custom-font takes a list of fonts in order of priority.
//     custom-font: ("JetBrains Mono", "Cascadia Mono"),
//     custom-size: 10pt,
//   ),
// )
// ```
